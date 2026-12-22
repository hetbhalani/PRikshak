import base64
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import jwt
from dotenv import load_dotenv

load_dotenv()

GITHUB_API_BASE = "https://api.github.com"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
_OWNER_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,98}[A-Za-z0-9])?$")


# Validate a public GitHub repository URL and return 'owner/repo'.
def parse_github_repo_url(url: str) -> str:
    raw = (url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme != "https" or parsed.netloc.lower() != "github.com":
        raise ValueError("Only https://github.com/<owner>/<repo> URLs are allowed")
    if parsed.query or parsed.fragment or parsed.params:
        raise ValueError("Repository URL must not include query parameters or fragments")

    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) != 2:
        raise ValueError("URL must match https://github.com/<owner>/<repo>")

    owner, repo = parts[0], parts[1]
    repo = repo.removesuffix(".git")
    if not _OWNER_REPO_SEGMENT_RE.match(owner) or not _OWNER_REPO_SEGMENT_RE.match(repo):
        raise ValueError("Invalid GitHub owner or repository name")
    return f"{owner}/{repo}"

# Cache installation tokens in memory: {installation_id: (token, expires_at_epoch)}
_TOKEN_CACHE: dict[int, tuple[str, float]] = {}


# Load the GitHub App PEM private key from env var or disk.
def _load_private_key() -> str:
    inline_key = os.getenv("GITHUB_PRIVATE_KEY", "").strip()
    if inline_key:
        return inline_key.replace("\\n", "\n")

    raw_path = os.getenv("GITHUB_PRIVATE_KEY_PATH", "").strip()
    if not raw_path:
        raise RuntimeError("GITHUB_PRIVATE_KEY or GITHUB_PRIVATE_KEY_PATH is not configured")

    key_path = Path(raw_path)
    if not key_path.is_absolute():
        key_path = PROJECT_ROOT / key_path

    if not key_path.exists():
        raise FileNotFoundError(f"key not found: {key_path}")

    return key_path.read_text(encoding="utf-8")


# Create a short-lived RS256 JWT to authenticate as the GitHub App.
def create_app_jwt() -> str:
    app_id = os.getenv("GITHUB_APP_ID", "").strip()
    if not app_id:
        raise RuntimeError("not configured")

    now = int(time.time())
    payload = {
        "iat": now - 60,  # Backdate 60s to tolerate minor clock drift
        "exp": now + 540,  # Valid for 9 minutes (GitHub max is 10 minutes)
        "iss": app_id,
    }
    private_key = _load_private_key()
    return jwt.encode(payload, private_key, algorithm="RS256")


# Send a request to the GitHub REST API (authenticated when token is provided).
async def _request(
    method: str,
    path: str,
    token: str | None,
    *,
    accept: str = "application/vnd.github+json",
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | list[Any] | None = None,
) -> httpx.Response:
    headers = {
        "Accept": accept,
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    async with httpx.AsyncClient(base_url=GITHUB_API_BASE, timeout=20.0) as client:
        response = await client.request(
            method,
            path,
            headers=headers,
            params=params,
            json=json_body,
        )
        response.raise_for_status()
        return response


# Resolve an installation token or fall back to optional GITHUB_TOKEN for public repos.
async def _resolve_token(installation_id: int | None) -> str | None:
    if installation_id is not None:
        return await get_installation_token(installation_id)
    env_token = os.getenv("GITHUB_TOKEN", "").strip()
    return env_token or None


# Return metadata for the authenticated GitHub App.
async def get_app_info() -> dict[str, Any]:
    resp = await _request("GET", "/app", create_app_jwt())
    return resp.json()


# List all installations of this GitHub App.
async def list_installations() -> list[dict[str, Any]]:
    resp = await _request("GET", "/app/installations", create_app_jwt())
    return resp.json()


# Exchange the App JWT for a cached 1-hour installation access token.
async def get_installation_token(installation_id: int) -> str:
    cached = _TOKEN_CACHE.get(installation_id)
    now = time.time()
    if cached and cached[1] - 300 > now:  # Refresh 5 mins before expiry
        return cached[0]

    resp = await _request(
        "POST",
        f"/app/installations/{installation_id}/access_tokens",
        create_app_jwt(),
    )
    data = resp.json()
    token = data["token"]
    # GitHub installation tokens expire in 1 hour (3600s)
    _TOKEN_CACHE[installation_id] = (token, now + 3600)
    return token


# List repositories accessible to a specific installation.
async def list_installation_repos(installation_id: int) -> list[dict[str, Any]]:
    token = await get_installation_token(installation_id)
    resp = await _request("GET", "/installation/repositories", token, params={"per_page": 100})
    return resp.json().get("repositories", [])


# Fetch raw unified diff text for a pull request.
async def get_pr_diff(
    repo_full_name: str,
    pr_number: int,
    installation_id: int | None = None,
) -> str:
    token = await _resolve_token(installation_id)
    resp = await _request(
        "GET",
        f"/repos/{repo_full_name}/pulls/{pr_number}",
        token,
        accept="application/vnd.github.v3.diff",
    )
    return resp.text


# Fetch the list of changed files and patches for a pull request.
async def get_pr_files(
    repo_full_name: str,
    pr_number: int,
    installation_id: int | None = None,
) -> list[dict[str, Any]]:
    token = await _resolve_token(installation_id)
    resp = await _request(
        "GET",
        f"/repos/{repo_full_name}/pulls/{pr_number}/files",
        token,
        params={"per_page": 100},
    )
    return resp.json()


# Fetch and decode a UTF-8 file from a GitHub repository.
async def get_file_content(
    repo_full_name: str,
    path: str,
    installation_id: int | None = None,
    *,
    ref: str | None = None,
) -> str:
    token = await _resolve_token(installation_id)
    params = {"ref": ref} if ref else None
    resp = await _request(
        "GET",
        f"/repos/{repo_full_name}/contents/{path.lstrip('/')}",
        token,
        params=params,
    )
    data = resp.json()
    if data.get("encoding") == "base64" and "content" in data:
        return base64.b64decode(data["content"]).decode("utf-8", errors="replace")
    return ""


# Fetch repository metadata (stars, forks, description, default branch).
async def get_repo_info(
    repo_full_name: str,
    installation_id: int | None = None,
) -> dict[str, Any]:
    token = await _resolve_token(installation_id)
    resp = await _request("GET", f"/repos/{repo_full_name}", token)
    return resp.json()


# Fetch an exact issue/PR total_count via GitHub Search API.
async def search_issue_count(
    repo_full_name: str,
    qualifier: str,
    installation_id: int | None = None,
) -> int:
    token = await _resolve_token(installation_id)
    resp = await _request(
        "GET",
        "/search/issues",
        token,
        params={"q": f"repo:{repo_full_name} {qualifier}", "per_page": 1},
    )
    return int(resp.json().get("total_count", 0))


# Fetch an issue along with its comment thread.
async def get_issue_and_comments(
    repo_full_name: str,
    issue_number: int,
    installation_id: int | None = None,
) -> dict[str, Any]:
    token = await _resolve_token(installation_id)
    issue_resp = await _request("GET", f"/repos/{repo_full_name}/issues/{issue_number}", token)
    comments_resp = await _request(
        "GET",
        f"/repos/{repo_full_name}/issues/{issue_number}/comments",
        token,
        params={"per_page": 100},
    )
    return {"issue": issue_resp.json(), "comments": comments_resp.json()}


# Fetch all labels defined in a repository.
async def list_repo_labels(
    repo_full_name: str,
    installation_id: int | None = None,
) -> list[dict[str, Any]]:
    token = await _resolve_token(installation_id)
    resp = await _request(
        "GET",
        f"/repos/{repo_full_name}/labels",
        token,
        params={"per_page": 100},
    )
    return resp.json()


# Fetch repository issues (excluding pull requests).
async def list_repo_issues(
    repo_full_name: str,
    installation_id: int | None = None,
    *,
    state: str = "all",
    labels: str | None = None,
    per_page: int = 100,
) -> list[dict[str, Any]]:
    token = await _resolve_token(installation_id)
    params: dict[str, Any] = {"state": state, "per_page": max(1, min(per_page, 100))}
    if labels:
        params["labels"] = labels
    resp = await _request(
        "GET",
        f"/repos/{repo_full_name}/issues",
        token,
        params=params,
    )
    return [item for item in resp.json() if "pull_request" not in item]


# Post a comment on an issue or pull request.
async def post_issue_comment(
    repo_full_name: str,
    issue_number: int,
    body: str,
    installation_id: int,
) -> dict[str, Any]:
    token = await get_installation_token(installation_id)
    resp = await _request(
        "POST",
        f"/repos/{repo_full_name}/issues/{issue_number}/comments",
        token,
        json_body={"body": body},
    )
    return resp.json()


# Apply labels to an issue or pull request.
async def add_issue_labels(
    repo_full_name: str,
    issue_number: int,
    labels: list[str],
    installation_id: int,
) -> list[dict[str, Any]]:
    token = await get_installation_token(installation_id)
    resp = await _request(
        "POST",
        f"/repos/{repo_full_name}/issues/{issue_number}/labels",
        token,
        json_body={"labels": labels},
    )
    return resp.json()


# Return the HEAD commit SHA for a branch.
async def get_branch_sha(
    repo_full_name: str,
    branch: str,
    installation_id: int,
) -> str:
    token = await get_installation_token(installation_id)
    resp = await _request("GET", f"/repos/{repo_full_name}/git/ref/heads/{branch}", token)
    return resp.json()["object"]["sha"]


# Create a new branch pointing at base_sha.
async def create_branch(
    repo_full_name: str,
    branch_name: str,
    base_sha: str,
    installation_id: int,
) -> dict[str, Any]:
    token = await get_installation_token(installation_id)
    resp = await _request(
        "POST",
        f"/repos/{repo_full_name}/git/refs",
        token,
        json_body={"ref": f"refs/heads/{branch_name}", "sha": base_sha},
    )
    return resp.json()


# Create or update a single file on a target branch using the GitHub Contents API.
async def upsert_file(
    repo_full_name: str,
    path: str,
    content: str,
    message: str,
    branch: str,
    installation_id: int,
) -> dict[str, Any]:
    token = await get_installation_token(installation_id)
    clean_path = path.lstrip("/")
    existing_sha: str | None = None
    try:
        get_resp = await _request(
            "GET",
            f"/repos/{repo_full_name}/contents/{clean_path}",
            token,
            params={"ref": branch},
        )
        existing_sha = get_resp.json().get("sha")
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code != 404:
            raise

    body: dict[str, Any] = {
        "message": message,
        "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
        "branch": branch,
    }
    if existing_sha:
        body["sha"] = existing_sha

    resp = await _request(
        "PUT",
        f"/repos/{repo_full_name}/contents/{clean_path}",
        token,
        json_body=body,
    )
    return resp.json()


# Open a Draft PR (hardcoded draft=True so PRikshak never opens ready-to-merge PRs).
async def open_draft_pr(
    repo_full_name: str,
    title: str,
    body: str,
    head_branch: str,
    base_branch: str,
    installation_id: int,
) -> dict[str, Any]:
    token = await get_installation_token(installation_id)
    resp = await _request(
        "POST",
        f"/repos/{repo_full_name}/pulls",
        token,
        json_body={
            "title": title,
            "body": body,
            "head": head_branch,
            "base": base_branch,
            "draft": True,
        },
    )
    return resp.json()


# Download a repository's source files into dest_dir for sandboxed test runs.
async def download_repo_snapshot(
    repo_full_name: str,
    dest_dir: str,
    installation_id: int | None = None,
    *,
    ref: str = "HEAD",
    max_files: int = 150,
) -> int:
    from pathlib import Path

    token = await _resolve_token(installation_id)
    tree_resp = await _request(
        "GET",
        f"/repos/{repo_full_name}/git/trees/{ref}",
        token,
        params={"recursive": "1"},
    )
    tree = tree_resp.json().get("tree", [])
    skip_prefixes = (".venv/", "venv/", "node_modules/", "__pycache__/", ".git/")
    allowed_names = {"pyproject.toml", "setup.cfg", "pytest.ini", "requirements.txt", "conftest.py"}
    root = Path(dest_dir).resolve()
    saved = 0

    for item in tree:
        if item.get("type") != "blob":
            continue
        rel = item.get("path", "")
        if any(rel.startswith(p) for p in skip_prefixes):
            continue
        if not (rel.endswith(".py") or Path(rel).name in allowed_names):
            continue
        target = (root / rel).resolve()
        if root not in target.parents:
            continue
        try:
            content = await get_file_content(repo_full_name, rel, installation_id, ref=ref)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            saved += 1
            if saved >= max_files:
                break
        except Exception:
            continue
    return saved


# Post a COMMENT-only pull request review with optional inline comments.
async def post_pr_review(
    repo_full_name: str,
    pr_number: int,
    body: str,
    comments: list[dict[str, Any]],
    installation_id: int,
) -> dict[str, Any]:
    token = await get_installation_token(installation_id)
    resp = await _request(
        "POST",
        f"/repos/{repo_full_name}/pulls/{pr_number}/reviews",
        token,
        json_body={
            "event": "COMMENT",  # Never APPROVE/MERGE automatically
            "body": body,
            "comments": comments,
        },
    )
    return resp.json()
