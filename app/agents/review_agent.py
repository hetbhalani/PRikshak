import asyncio
import json
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.guardrails import ReviewOutput, sanitize_untrusted, validate_review_output
from app.agents.llm import generate_structured, load_prompt
from app.mcp.repo_server import get_diff, get_style_rules, search_code

HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


class ReviewState(TypedDict, total=False):
    repo_full_name: str
    pr_number: int
    installation_id: int
    diff_data: dict[str, Any]
    style_rules: dict[str, Any]
    code_context: list[dict[str, Any]]
    valid_diff_lines: dict[str, set[int]]
    draft_review: ReviewOutput
    critiqued_review: ReviewOutput
    validated_review: ReviewOutput
    passes_confidence: bool
    review_body: str
    inline_comments: list[dict[str, Any]]


# Parse unified diff to map each changed file to its valid commentable new-file line numbers.
def _extract_valid_diff_lines(diff_text: str) -> dict[str, set[int]]:
    valid: dict[str, set[int]] = {}
    current_file: str | None = None
    new_line = 0

    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:].strip()
            valid.setdefault(current_file, set())
        elif line.startswith("@@ ") and current_file:
            match = HUNK_HEADER_RE.match(line)
            if match:
                new_line = int(match.group(1))
        elif current_file and new_line > 0:
            if line.startswith("+") and not line.startswith("+++"):
                valid[current_file].add(new_line)
                new_line += 1
            elif (line.startswith("-") and not line.startswith("---")) or line.startswith("\\"):
                continue
            else:
                valid[current_file].add(new_line)
                new_line += 1

    return valid


# Fetch PR diff, style rules, and related indexed code via repo-mcp tools.
async def _fetch_context(state: ReviewState) -> dict[str, Any]:
    repo = state["repo_full_name"]
    pr_num = state["pr_number"]
    inst_id = state["installation_id"]

    diff_data, style_rules = await asyncio.gather(
        get_diff(repo, pr_num, inst_id),
        get_style_rules(repo, inst_id),
    )

    changed_files = [f.get("filename", "") for f in diff_data.get("files", [])]
    diff_text = diff_data.get("diff", "")
    search_query = f"{' '.join(changed_files)} {diff_text[:400]}".strip()
    code_context = await search_code(repo, search_query, top_k=5)
    valid_lines = _extract_valid_diff_lines(diff_text)

    return {
        "diff_data": diff_data,
        "style_rules": style_rules,
        "code_context": code_context,
        "valid_diff_lines": valid_lines,
    }


# Pass 1: review the diff with codebase and style context.
async def _review_pass(state: ReviewState) -> dict[str, Any]:
    diff_text = sanitize_untrusted(state["diff_data"].get("diff", "")[:12000])
    code_ctx = sanitize_untrusted(json.dumps(state["code_context"], indent=2))
    user_content = (
        "<style_rules>\n"
        f"{sanitize_untrusted(json.dumps(state['style_rules'].get('configs', {}), indent=2))}\n"
        "</style_rules>\n\n"
        "<code_context>\n"
        f"{code_ctx}\n"
        "</code_context>\n\n"
        "<untrusted_pr_data>\n"
        f"<diff>\n{diff_text}\n</diff>\n"
        "</untrusted_pr_data>"
    )

    draft = await asyncio.to_thread(
        generate_structured,
        load_prompt("review"),
        user_content,
        ReviewOutput,
        trace_name="pr_review_pass1",
    )
    return {"draft_review": draft}


# Pass 2: critique and filter out noisy or invalid findings.
async def _critique_pass(state: ReviewState) -> dict[str, Any]:
    draft = state["draft_review"]
    if not draft.findings:
        return {"critiqued_review": draft}

    diff_text = sanitize_untrusted(state["diff_data"].get("diff", "")[:12000])
    user_content = (
        "<style_rules>\n"
        f"{sanitize_untrusted(json.dumps(state['style_rules'].get('configs', {}), indent=2))}\n"
        "</style_rules>\n\n"
        "<untrusted_pr_data>\n"
        f"<diff>\n{diff_text}\n</diff>\n"
        "</untrusted_pr_data>\n\n"
        "<draft_review>\n"
        f"{draft.model_dump_json(indent=2)}\n"
        "</draft_review>"
    )

    critiqued = await asyncio.to_thread(
        generate_structured,
        load_prompt("critique"),
        user_content,
        ReviewOutput,
        trace_name="pr_review_critique_pass2",
    )
    return {"critiqued_review": critiqued}


# Apply guardrails and align inline comments to valid GitHub diff lines.
async def _apply_guardrails(state: ReviewState) -> dict[str, Any]:
    validated, passes = validate_review_output(state["critiqued_review"])
    valid_lines = state.get("valid_diff_lines", {})

    inline_comments: list[dict[str, Any]] = []
    extra_notes: list[str] = []

    for finding in validated.findings:
        body = f"**[{finding.severity.upper()}]** {finding.message}"
        if finding.suggestion:
            body += f"\n\n**Suggestion:**\n```python\n{finding.suggestion}\n```"

        allowed_for_file = valid_lines.get(finding.path, set())
        if finding.line in allowed_for_file:
            inline_comments.append(
                {
                    "path": finding.path,
                    "line": finding.line,
                    "side": "RIGHT",
                    "body": body,
                }
            )
        else:
            extra_notes.append(f"- `{finding.path}:{finding.line}` — {body}")

    summary_lines = [
        "### PRikshak Code Review",
        "",
        validated.summary,
        "",
        f"**Confidence:** `{validated.confidence:.2f}` | **Inline findings:** `{len(inline_comments)}`",
    ]
    if extra_notes:
        summary_lines.append("\n**Additional observations:**")
        summary_lines.extend(extra_notes)
    if not passes:
        summary_lines.append(
            "\n> _Low confidence review — inline comments were withheld; human review recommended._"
        )

    return {
        "validated_review": validated,
        "passes_confidence": passes,
        "review_body": "\n".join(summary_lines),
        "inline_comments": inline_comments,
    }


# Build the compiled LangGraph 2-pass PR review workflow.
def _build_review_graph():
    graph = StateGraph(ReviewState)
    graph.add_node("fetch_context", _fetch_context)
    graph.add_node("review_pass", _review_pass)
    graph.add_node("critique_pass", _critique_pass)
    graph.add_node("apply_guardrails", _apply_guardrails)

    graph.add_edge(START, "fetch_context")
    graph.add_edge("fetch_context", "review_pass")
    graph.add_edge("review_pass", "critique_pass")
    graph.add_edge("critique_pass", "apply_guardrails")
    graph.add_edge("apply_guardrails", END)
    return graph.compile()


_review_graph = _build_review_graph()


# Run the full 2-pass PR review workflow for a GitHub pull request.
async def run_pr_review(
    repo_full_name: str,
    pr_number: int,
    installation_id: int,
) -> dict[str, Any]:
    result = await _review_graph.ainvoke(
        {
            "repo_full_name": repo_full_name,
            "pr_number": pr_number,
            "installation_id": installation_id,
        }
    )
    validated: ReviewOutput = result["validated_review"]
    return {
        "summary": validated.summary,
        "confidence": validated.confidence,
        "passes_confidence": result["passes_confidence"],
        "review_body": result["review_body"],
        "inline_comments": result["inline_comments"],
    }
