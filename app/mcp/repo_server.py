import asyncio
from pathlib import PurePosixPath
from typing import Any

import httpx
import psycopg
from mcp.server.mcpserver import MCPServer

from app.db import get_database_url
from app.github import get_file_content, get_pr_diff, get_pr_files
from app.indexing.search import hybrid_search

repo_mcp = MCPServer("repo-mcp")

STYLE_CONFIG_FILES = (
    "pyproject.toml",
    "ruff.toml",
    ".ruff.toml",
    ".flake8",
    "setup.cfg",
)

_BLOCKED_FILENAMES = {
    ".env",
    ".npmrc",
    ".pypirc",
    "id_rsa",
    "id_ed25519",
    "credentials.json",
    "secrets.json",
}
_BLOCKED_SUFFIXES = (".pem", ".key", ".p12", ".pfx")


# Return False for path traversal, absolute paths, or common secret files.
def _is_safe_repo_path(path: str) -> bool:
    normalized = path.replace("\\", "/").strip()
    if not normalized or normalized.startswith("/") or "\x00" in normalized:
        return False
    pure = PurePosixPath(normalized)
    if ".." in pure.parts:
        return False
    name = pure.name.lower()
    return not (name in _BLOCKED_FILENAMES or name.startswith(".env.") or name.endswith(_BLOCKED_SUFFIXES))


# Look up the internal database repo_id for a GitHub full_name.
def _get_repo_id(repo_full_name: str) -> int | None:
    with psycopg.connect(get_database_url()) as conn, conn.cursor() as cur:
        cur.execute("SELECT id FROM repos WHERE full_name = %s", (repo_full_name,))
        row = cur.fetchone()
        return row[0] if row else None


@repo_mcp.tool()
async def search_code(repo_full_name: str, query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Search indexed Python code chunks in a repository using hybrid BM25 + semantic vector search."""
    repo_id = await asyncio.to_thread(_get_repo_id, repo_full_name)
    if repo_id is None:
        return [{"error": f"Repository '{repo_full_name}' is not indexed yet."}]

    results = await hybrid_search(repo_id, query, top_k=top_k)
    if not results:
        return [{"info": f"No matching code chunks found in '{repo_full_name}'."}]
    return results


@repo_mcp.tool()
async def get_file(
    repo_full_name: str,
    path: str,
    installation_id: int | None = None,
    ref: str | None = None,
) -> dict[str, Any]:
    """Fetch the full UTF-8 content of a file from a GitHub repository at an optional git ref."""
    if not _is_safe_repo_path(path):
        return {"path": path, "error": "Blocked unsafe or sensitive file path."}
    try:
        content = await get_file_content(repo_full_name, path, installation_id, ref=ref)
        return {"path": path, "ref": ref, "content": content}
    except httpx.HTTPError as exc:
        return {"path": path, "error": f"Could not fetch file: {exc}"}


@repo_mcp.tool()
async def get_diff(
    repo_full_name: str,
    pr_number: int,
    installation_id: int | None = None,
) -> dict[str, Any]:
    """Fetch the unified diff and changed-file summary for a GitHub pull request."""
    diff_text = await get_pr_diff(repo_full_name, pr_number, installation_id)
    files = await get_pr_files(repo_full_name, pr_number, installation_id)
    return {
        "pr_number": pr_number,
        "files": [
            {
                "filename": f.get("filename"),
                "status": f.get("status"),
                "additions": f.get("additions"),
                "deletions": f.get("deletions"),
            }
            for f in files
        ],
        "diff": diff_text,
    }


@repo_mcp.tool()
async def get_style_rules(
    repo_full_name: str,
    installation_id: int | None = None,
) -> dict[str, Any]:
    """Read repository lint and formatting config files (pyproject.toml, ruff.toml, .flake8, setup.cfg)."""
    found: dict[str, str] = {}
    for path in STYLE_CONFIG_FILES:
        try:
            content = await get_file_content(repo_full_name, path, installation_id)
            if content:
                found[path] = content
        except httpx.HTTPError:
            continue
    return {"repo": repo_full_name, "configs": found}


if __name__ == "__main__":
    repo_mcp.run()
