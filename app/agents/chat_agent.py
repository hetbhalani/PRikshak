import asyncio
import json
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.agents.guardrails import redact_secrets, sanitize_untrusted
from app.agents.llm import generate_structured, load_prompt
from app.mcp.issues_server import (
    get_repo_stats,
    get_thread,
    list_recent_issues,
    search_similar,
)
from app.mcp.repo_server import get_style_rules, search_code

PLAN_SYSTEM_PROMPT = (
    "You route a user's question about a GitHub repository to read-only MCP tools. "
    "Pick only the tools needed:\n"
    "- need_code_search: true for any question about what the codebase does, how it works, or where logic lives (overview, architecture, modules, functions, files, features, bugs); set a concise descriptive code_query.\n"
    "- need_style_rules: true for linting, formatting, Python version, or pyproject/ruff config questions.\n"
    "- need_repo_stats: true for repository metadata or counts (issues, PRs, stars, forks, description, default branch), or broad overview questions where metadata adds context.\n"
    "- need_issues_search: true to search issues by topic (e.g., 'UI bug', 'crash', 'login') with issue_query.\n"
    "- need_recent_issues: true to list newest/open/closed/labeled issues.\n"
    "- issue_number: set to an integer ONLY if the user explicitly mentions a specific issue number (e.g., #12, issue 12).\n"
    "- is_fix_request: true ONLY if the user explicitly asks to FIX, EDIT, PATCH, MODIFY, ADD, or REFACTOR code (e.g., 'fix the bug in temp.py', 'add input validation'). False for questions like 'what does this do?' or 'are there any bugs?'."
)


class ChatPlan(BaseModel):
    need_code_search: bool = False
    code_query: str = ""
    need_style_rules: bool = False
    need_repo_stats: bool = False
    need_issues_search: bool = False
    issue_query: str = ""
    need_recent_issues: bool = False
    recent_state: Literal["open", "closed", "all"] = "open"
    recent_label: str | None = None
    issue_number: int | None = Field(default=None, ge=1)
    is_fix_request: bool = False


class ChatAnswer(BaseModel):
    answer: str
    citations: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class ChatState(TypedDict, total=False):
    repo_full_name: str
    question: str
    installation_id: int | None
    plan: ChatPlan
    context: dict[str, Any]
    tools_used: list[str]
    final_answer: ChatAnswer


# Plan which read-only MCP tools to call for the user's question.
async def _plan_tools(state: ChatState) -> dict[str, Any]:
    plan_input = f"Repository: {state['repo_full_name']}\nQuestion: {state['question']}"
    plan = await asyncio.to_thread(
        generate_structured,
        PLAN_SYSTEM_PROMPT,
        plan_input,
        ChatPlan,
        trace_name="chat_plan_tools",
    )
    # Fallback to code search if the planner picked no tools at all.
    if not any(
        (
            plan.need_code_search,
            plan.need_style_rules,
            plan.need_repo_stats,
            plan.need_issues_search,
            plan.need_recent_issues,
            plan.issue_number is not None,
        )
    ):
        plan = plan.model_copy(
            update={"need_code_search": True, "code_query": state["question"][:200]}
        )
    return {"plan": plan}


# Execute selected read-only MCP tools concurrently and collect structured context.
async def _fetch_context(state: ChatState) -> dict[str, Any]:
    repo = state["repo_full_name"]
    inst_id = state.get("installation_id")
    plan = state["plan"]
    question = state["question"]

    tasks: dict[str, Any] = {}
    if plan.need_code_search:
        query = (plan.code_query or question)[:300]
        tasks["code_chunks"] = search_code(repo, query, top_k=6)
    if plan.need_style_rules:
        tasks["style_rules"] = get_style_rules(repo, inst_id)
    if plan.need_repo_stats:
        tasks["repo_stats"] = get_repo_stats(repo, inst_id)
    if plan.need_issues_search:
        q = (plan.issue_query or question)[:300]
        tasks["matching_issues"] = search_similar(repo, q, inst_id, top_k=6)
    if plan.need_recent_issues:
        tasks["recent_issues"] = list_recent_issues(
            repo,
            state=plan.recent_state,
            label=plan.recent_label,
            limit=10,
            installation_id=inst_id,
        )
    if plan.issue_number is not None:
        tasks["issue_thread"] = get_thread(repo, plan.issue_number, inst_id)

    keys = list(tasks.keys())
    results = await asyncio.gather(*tasks.values(), return_exceptions=True)

    context: dict[str, Any] = {}
    for key, val in zip(keys, results):
        if isinstance(val, Exception):
            context[key] = {"error": f"Tool failed: {val}"}
        else:
            context[key] = val

    return {"context": context, "tools_used": keys}


# Answer the question over XML-isolated context and redact any leaked secrets.
async def _answer_question(state: ChatState) -> dict[str, Any]:
    raw_context = json.dumps(state.get("context", {}), indent=2)[:18000]
    safe_context = sanitize_untrusted(raw_context)
    safe_question = sanitize_untrusted(state["question"])

    user_content = (
        f"<repository>{state['repo_full_name']}</repository>\n"
        f"<user_question>{safe_question}</user_question>\n\n"
        "<untrusted_repo_data>\n"
        f"{safe_context}\n"
        "</untrusted_repo_data>"
    )

    raw_answer = await asyncio.to_thread(
        generate_structured,
        load_prompt("chat"),
        user_content,
        ChatAnswer,
        trace_name="chat_answer",
    )
    cleaned = raw_answer.model_copy(
        update={
            "answer": redact_secrets(raw_answer.answer),
            "citations": [redact_secrets(c) for c in raw_answer.citations[:8]],
        }
    )
    return {"final_answer": cleaned}


# Build the compiled LangGraph read-only Repo Q&A workflow.
def _build_chat_graph():
    graph = StateGraph(ChatState)
    graph.add_node("plan_tools", _plan_tools)
    graph.add_node("fetch_context", _fetch_context)
    graph.add_node("answer_question", _answer_question)

    graph.add_edge(START, "plan_tools")
    graph.add_edge("plan_tools", "fetch_context")
    graph.add_edge("fetch_context", "answer_question")
    graph.add_edge("answer_question", END)
    return graph.compile()


_chat_graph = _build_chat_graph()


# Run the read-only Repo Q&A workflow for a repository and user question.
async def run_repo_chat(
    repo_full_name: str,
    question: str,
    installation_id: int | None = None,
) -> dict[str, Any]:
    result = await _chat_graph.ainvoke(
        {
            "repo_full_name": repo_full_name,
            "question": question.strip(),
            "installation_id": installation_id,
        }
    )
    final: ChatAnswer = result["final_answer"]
    plan: ChatPlan | None = result.get("plan")
    return {
        "answer": final.answer,
        "citations": final.citations,
        "confidence": final.confidence,
        "tools_used": result.get("tools_used", []),
        "is_fix_request": bool(plan and plan.is_fix_request),
        "issue_number": plan.issue_number if plan else None,
    }
