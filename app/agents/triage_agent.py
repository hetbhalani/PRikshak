import asyncio
import json
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.guardrails import TriageOutput, sanitize_untrusted, validate_triage_output
from app.agents.llm import generate_structured, load_prompt
from app.mcp.issues_server import get_labels, get_thread, search_similar


class TriageState(TypedDict, total=False):
    repo_full_name: str
    issue_number: int
    installation_id: int
    thread: dict[str, Any]
    available_labels: list[dict[str, str]]
    similar_issues: list[dict[str, Any]]
    raw_output: TriageOutput
    validated_output: TriageOutput
    passes_confidence: bool
    formatted_comment: str


# Fetch issue thread, repo labels, and similar issues via issues-mcp tools.
async def _fetch_context(state: TriageState) -> dict[str, Any]:
    repo = state["repo_full_name"]
    issue_num = state["issue_number"]
    inst_id = state["installation_id"]

    thread, labels = await asyncio.gather(
        get_thread(repo, issue_num, inst_id),
        get_labels(repo, inst_id),
    )
    query = f"{thread.get('title', '')} {thread.get('body', '')}"[:500]
    similar = await search_similar(repo, query, inst_id, top_k=5)
    similar = [item for item in similar if item.get("number") != issue_num]

    return {
        "thread": thread,
        "available_labels": labels,
        "similar_issues": similar,
    }


# Run Gemini structured triage over XML-isolated issue context.
async def _analyze_issue(state: TriageState) -> dict[str, Any]:
    thread = state["thread"]
    labels = state["available_labels"]
    similar = state["similar_issues"]

    user_content = (
        "<available_labels>\n"
        f"{json.dumps(labels, indent=2)}\n"
        "</available_labels>\n\n"
        "<similar_issues>\n"
        f"{sanitize_untrusted(json.dumps(similar, indent=2))}\n"
        "</similar_issues>\n\n"
        "<untrusted_issue_data>\n"
        f"<issue_number>{thread.get('number')}</issue_number>\n"
        f"<issue_title>{sanitize_untrusted(str(thread.get('title', '')))}</issue_title>\n"
        f"<issue_body>{sanitize_untrusted(str(thread.get('body', '')))}</issue_body>\n"
        f"<comments>{sanitize_untrusted(json.dumps(thread.get('comments', []), indent=2))}</comments>\n"
        "</untrusted_issue_data>"
    )

    system_prompt = load_prompt("triage")
    output = await asyncio.to_thread(
        generate_structured,
        system_prompt,
        user_content,
        TriageOutput,
        trace_name="triage_agent",
    )
    return {"raw_output": output}


# Validate labels, redact secrets, and enforce confidence gate.
async def _apply_guardrails(state: TriageState) -> dict[str, Any]:
    label_names = [lbl["name"] for lbl in state["available_labels"] if lbl.get("name")]
    validated, passes = validate_triage_output(state["raw_output"], label_names)

    lines = [
        "### PRikshak Triage",
        "",
        validated.reply_comment,
        "",
        f"**Severity:** `{validated.severity}` | **Confidence:** `{validated.confidence:.2f}`",
    ]
    if validated.duplicate_of:
        lines.append(f"**Possible duplicate of:** #{validated.duplicate_of}")
    if validated.missing_info:
        lines.append("\n**Helpful info to add:**")
        for item in validated.missing_info:
            lines.append(f"- {item}")
    if not passes:
        lines.append(
            "\n> _Low confidence triage — labels were not auto-applied; human review recommended._"
        )

    return {
        "validated_output": validated,
        "passes_confidence": passes,
        "formatted_comment": "\n".join(lines),
    }


# Build the compiled LangGraph triage workflow.
def _build_triage_graph():
    graph = StateGraph(TriageState)
    graph.add_node("fetch_context", _fetch_context)
    graph.add_node("analyze_issue", _analyze_issue)
    graph.add_node("apply_guardrails", _apply_guardrails)

    graph.add_edge(START, "fetch_context")
    graph.add_edge("fetch_context", "analyze_issue")
    graph.add_edge("analyze_issue", "apply_guardrails")
    graph.add_edge("apply_guardrails", END)
    return graph.compile()


_triage_graph = _build_triage_graph()


# Run the full triage workflow for a GitHub issue.
async def run_triage(
    repo_full_name: str,
    issue_number: int,
    installation_id: int,
) -> dict[str, Any]:
    result = await _triage_graph.ainvoke(
        {
            "repo_full_name": repo_full_name,
            "issue_number": issue_number,
            "installation_id": installation_id,
        }
    )
    validated: TriageOutput = result["validated_output"]
    return {
        "labels": validated.labels,
        "severity": validated.severity,
        "duplicate_of": validated.duplicate_of,
        "confidence": validated.confidence,
        "passes_confidence": result["passes_confidence"],
        "comment_body": result["formatted_comment"],
    }
