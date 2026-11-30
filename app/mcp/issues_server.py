from typing import Any

from mcp.server.mcpserver import MCPServer
from rank_bm25 import BM25Okapi

from app.github import get_issue_and_comments, list_repo_issues, list_repo_labels

issues_mcp = MCPServer("issues-mcp")


@issues_mcp.tool()
async def search_similar(
    repo_full_name: str,
    query: str,
    installation_id: int,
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
    installation_id: int,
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
async def get_labels(repo_full_name: str, installation_id: int) -> list[dict[str, str]]:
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
