import asyncio
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.agents.guardrails import redact_secrets, sanitize_untrusted
from app.agents.llm import generate_structured, load_prompt
from app.mcp.issues_server import get_thread
from app.mcp.repo_server import _is_safe_repo_path, search_code
from app.sandbox.runner import apply_file_edits, run_in_sandbox

MAX_FIX_ATTEMPTS = 2


class FileEdit(BaseModel):
    path: str = Field(min_length=1)
    content: str


class FixPlan(BaseModel):
    summary: str
    edits: list[FileEdit] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class FixerState(TypedDict, total=False):
    repo_full_name: str
    issue_number: int | None
    instruction: str | None
    installation_id: int | None
    repo_dir: str
    test_cmd: list[str] | None
    thread: dict[str, Any]
    code_context: list[dict[str, Any]]
    attempt: int
    fix_plan: FixPlan
    applied_paths: list[str]
    test_result: dict[str, Any]
    last_error: str


# Fetch the target issue thread (or direct prompt instruction) and relevant code chunks.
async def _fetch_context(state: FixerState) -> dict[str, Any]:
    repo = state["repo_full_name"]
    issue_num = state.get("issue_number")
    instruction = (state.get("instruction") or "").strip()
    inst_id = state.get("installation_id")

    if instruction:
        thread: dict[str, Any] = {
            "number": issue_num,
            "title": "Direct user coding request",
            "body": instruction,
            "comments": [],
        }
        query = instruction[:400]
    elif issue_num is not None:
        thread = await get_thread(repo, issue_num, inst_id)
        query = f"{thread.get('title', '')} {thread.get('body', '')}"[:400].strip()
    else:
        raise ValueError("Either issue_number or instruction is required for run_fixer.")

    code_context = await search_code(repo, query or "main", top_k=6)
    return {"thread": thread, "code_context": code_context, "attempt": 0}


# Load full file contents for matched paths from repo_dir so the LLM can return complete edits.
def _load_candidate_files(repo_dir: str, code_context: list[dict[str, Any]], max_files: int = 3) -> dict[str, str]:
    root = Path(repo_dir).resolve()
    seen: list[str] = []
    for chunk in code_context:
        path = chunk.get("path", "")
        if path and path not in seen and _is_safe_repo_path(path):
            seen.append(path)
        if len(seen) >= max_files:
            break

    files: dict[str, str] = {}
    for rel in seen:
        target = (root / rel).resolve()
        if root in target.parents and target.is_file():
            files[rel] = target.read_text(encoding="utf-8", errors="replace")[:8000]
    return files


# Ask the LLM for a minimal safe patch over XML-isolated issue and code context.
async def _generate_fix(state: FixerState) -> dict[str, Any]:
    thread = state.get("thread", {})
    code_context = state.get("code_context", [])
    last_error = state.get("last_error", "")
    full_files = await asyncio.to_thread(_load_candidate_files, state["repo_dir"], code_context)

    files_block = ""
    if full_files:
        parts = [
            f"<file path=\"{path}\">\n{sanitize_untrusted(content)}\n</file>"
            for path, content in full_files.items()
        ]
        files_block = "\n\n<full_files>\n" + "\n".join(parts) + "\n</full_files>"

    failure_block = ""
    if last_error:
        failure_block = (
            "\n\n<previous_test_failure>\n"
            f"{sanitize_untrusted(last_error[:3000])}\n"
            "</previous_test_failure>"
        )

    user_content = (
        f"<repository>{state['repo_full_name']}</repository>\n"
        "<untrusted_issue_data>\n"
        f"<issue_number>{thread.get('number')}</issue_number>\n"
        f"<issue_title>{sanitize_untrusted(str(thread.get('title', '')))}</issue_title>\n"
        f"<issue_body>{sanitize_untrusted(str(thread.get('body', '')))}</issue_body>\n"
        f"<comments>{sanitize_untrusted(json.dumps(thread.get('comments', []), indent=2)[:4000])}</comments>\n"
        "</untrusted_issue_data>\n\n"
        "<untrusted_repo_data>\n"
        f"{sanitize_untrusted(json.dumps(code_context, indent=2)[:6000])}"
        f"{files_block}\n"
        "</untrusted_repo_data>"
        f"{failure_block}"
    )

    plan = await asyncio.to_thread(
        generate_structured,
        load_prompt("fixer"),
        user_content,
        FixPlan,
        trace_name="fixer_generate_patch",
    )

    # Filter out any unsafe or sensitive file paths before touching disk.
    normalized_edits = [
        e.model_copy(update={"path": e.path.strip().removeprefix("./")})
        for e in plan.edits
    ]
    safe_edits = [e for e in normalized_edits if _is_safe_repo_path(e.path)]
    print(
        f"[fixer] attempt={state.get('attempt', 0) + 1} "
        f"raw_edits={[e.path for e in plan.edits]} "
        f"safe_edits={[e.path for e in safe_edits]}"
    )
    cleaned_plan = plan.model_copy(
        update={
            "summary": redact_secrets(plan.summary),
            "edits": safe_edits,
        }
    )
    return {"fix_plan": cleaned_plan, "attempt": state.get("attempt", 0) + 1}


# Copy repo into a temp dir, apply the proposed edits, and run pytest in Docker sandbox.
async def _verify_in_sandbox(state: FixerState) -> dict[str, Any]:
    plan = state["fix_plan"]
    if not plan.edits:
        return {
            "applied_paths": [],
            "test_result": {
                "passed": False,
                "exit_code": -1,
                "stdout": "",
                "stderr": "No safe edits proposed.",
                "timed_out": False,
            },
            "last_error": "No safe edits proposed.",
        }

    source_dir = Path(state["repo_dir"]).resolve()
    raw_edits = [{"path": e.path, "content": e.content} for e in plan.edits]

    def _run_isolated() -> tuple[list[str], dict[str, Any]]:
        with tempfile.TemporaryDirectory(prefix="prikshak_fix_") as tmp:
            work_dir = Path(tmp) / "repo"
            shutil.copytree(source_dir, work_dir, ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__"))
            applied = apply_file_edits(work_dir, raw_edits)
            result = run_in_sandbox(work_dir, test_cmd=state.get("test_cmd"))
            return applied, result

    try:
        applied_paths, result = await asyncio.to_thread(_run_isolated)
    except ValueError as exc:
        err = redact_secrets(str(exc))
        return {
            "applied_paths": [],
            "test_result": {"passed": False, "exit_code": -1, "stdout": "", "stderr": err, "timed_out": False},
            "last_error": err,
        }

    combined_error = ""
    if not result.get("passed"):
        combined_error = f"STDOUT:\n{result.get('stdout', '')}\nSTDERR:\n{result.get('stderr', '')}".strip()

    return {
        "applied_paths": applied_paths,
        "test_result": result,
        "last_error": combined_error,
    }


# Retry once if the sandbox tests failed and safe edits were produced.
def _should_retry(state: FixerState) -> str:
    result = state.get("test_result", {})
    plan = state.get("fix_plan")
    if result.get("passed"):
        return END
    if plan and plan.edits and state.get("attempt", 0) < MAX_FIX_ATTEMPTS:
        return "generate_fix"
    return END


# Build the compiled LangGraph sandboxed Fixer workflow.
def _build_fixer_graph():
    graph = StateGraph(FixerState)
    graph.add_node("fetch_context", _fetch_context)
    graph.add_node("generate_fix", _generate_fix)
    graph.add_node("verify_in_sandbox", _verify_in_sandbox)

    graph.add_edge(START, "fetch_context")
    graph.add_edge("fetch_context", "generate_fix")
    graph.add_edge("generate_fix", "verify_in_sandbox")
    graph.add_conditional_edges(
        "verify_in_sandbox",
        _should_retry,
        {"generate_fix": "generate_fix", END: END},
    )
    return graph.compile()


_fixer_graph = _build_fixer_graph()


# Run the sandboxed Python Fixer agent against a local repository snapshot.
async def run_fixer(
    repo_full_name: str,
    issue_number: int | None,
    repo_dir: str | Path,
    installation_id: int | None = None,
    *,
    instruction: str | None = None,
    test_cmd: list[str] | None = None,
) -> dict[str, Any]:
    result = await _fixer_graph.ainvoke(
        {
            "repo_full_name": repo_full_name,
            "issue_number": issue_number,
            "instruction": instruction,
            "installation_id": installation_id,
            "repo_dir": str(repo_dir),
            "test_cmd": test_cmd,
        }
    )
    plan: FixPlan = result["fix_plan"]
    test_result = result.get("test_result", {})
    return {
        "passed": bool(test_result.get("passed")),
        "summary": plan.summary,
        "confidence": plan.confidence,
        "attempts": result.get("attempt", 0),
        "applied_paths": result.get("applied_paths", []),
        "edits": [{"path": e.path, "content": e.content} for e in plan.edits],
        "test_result": test_result,
    }
