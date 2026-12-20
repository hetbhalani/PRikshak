import asyncio
from typing import Any

from mcp.server.mcpserver import MCPServer
from rank_bm25 import BM25Okapi

from app.github import (
    get_issue_and_comments,
    get_repo_info,
    list_repo_issues,
    list_repo_labels,
    search_issue_count,
)

issues_mcp = MCPServer("issues-mcp")


@issues_mcp.tool()
async def get_repo_stats(
    repo_full_name: str,
    installation_id: int | None = None,
) -> dict[str, Any]:
    """Fetch exact open/closed issue and PR counts plus basic repository metadata."""
    info, open_issues, closed_issues, open_prs, closed_prs = await asyncio.gather(
        get_repo_info(repo_full_name, installation_id),
        search_issue_count(repo_full_name, "is:issue is:open", installation_id),
        search_issue_count(repo_full_name, "is:issue is:closed", installation_id),
        search_issue_count(repo_full_name, "is:pr is:open", installation_id),
        search_issue_count(repo_full_name, "is:pr is:closed", installation_id),
    )
    return {
        "repo": repo_full_name,
        "description": info.get("description") or "",
        "default_branch": info.get("default_branch") or "main",
        "stars": int(info.get("stargazers_count", 0)),
        "forks": int(info.get("forks_count", 0)),
        "open_issues": open_issues,
        "closed_issues": closed_issues,
        "open_prs": open_prs,
        "closed_prs": closed_prs,
    }


@issues_mcp.tool()
async def list_recent_issues(
    repo_full_name: str,
    state: str = "open",
    label: str | None = None,
    limit: int = 10,
    installation_id: int | None = None,
) -> list[dict[str, Any]]:
    """List recent GitHub issues filtered by state ('open', 'closed', 'all') and optional label."""
    normalized_state = state if state in {"open", "closed", "all"} else "open"
    capped_limit = max(1, min(limit, 25))
    issues = await list_repo_issues(
        repo_full_name,
        installation_id,
        state=normalized_state,
        labels=label.strip() if label and label.strip() else None,
        per_page=100,
    )
    return [
        {
            "number": issue.get("number"),
            "title": issue.get("title"),
            "state": issue.get("state"),
            "labels": [lbl.get("name") for lbl in issue.get("labels", [])],
            "created_at": issue.get("created_at"),
            "html_url": issue.get("html_url"),
        }
        for issue in issues[:capped_limit]
    ]


@issues_mcp.tool()
async def search_similar(
    repo_full_name: str,
    query: str,
    installation_id: int | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Search existing open and closed GitHub issues in a repository for duplicates or related threads."""
    issues = await list_repo_issues(repo_full_name, installation_id, state="all")
    if not issues:
        return []

    corpus = [
        f"{issue.get('title', '')} {issue.get('body') or ''}".lower().split()
        for issue in issues
    ]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(query.lower().split())

    ranked = sorted(
        zip(issues, scores),
        key=lambda pair: float(pair[1]),
        reverse=True,
    )

    results: list[dict[str, Any]] = []
    for issue, score in ranked[:top_k]:
        if float(score) <= 0:
            continue
        results.append(
            {
                "number": issue.get("number"),
                "title": issue.get("title"),
                "state": issue.get("state"),
                "score": round(float(score), 4),
                "labels": [lbl.get("name") for lbl in issue.get("labels", [])],
                "html_url": issue.get("html_url"),
            }
        )
    return results


@issues_mcp.tool()
async def get_thread(
    repo_full_name: str,
    issue_number: int,
    installation_id: int | None = None,
) -> dict[str, Any]:
    """Fetch a GitHub issue's title, body, labels, state, and full comment thread."""
    data = await get_issue_and_comments(repo_full_name, issue_number, installation_id)
    issue = data.get("issue", {})
    comments = data.get("comments", [])
    return {
        "number": issue.get("number"),
        "title": issue.get("title"),
        "state": issue.get("state"),
        "author": issue.get("user", {}).get("login"),
        "labels": [lbl.get("name") for lbl in issue.get("labels", [])],
        "body": issue.get("body") or "",
        "comments": [
            {
                "author": c.get("user", {}).get("login"),
                "created_at": c.get("created_at"),
                "body": c.get("body") or "",
            }
            for c in comments
        ],
    }


@issues_mcp.tool()
async def get_labels(
    repo_full_name: str,
    installation_id: int | None = None,
) -> list[dict[str, str]]:
    """List all available labels and their descriptions in a GitHub repository."""
    labels = await list_repo_labels(repo_full_name, installation_id)
    return [
        {
            "name": lbl.get("name", ""),
            "description": lbl.get("description") or "",
        }
        for lbl in labels
    ]


if __name__ == "__main__":
    issues_mcp.run()
