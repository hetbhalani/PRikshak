import asyncio
import hmac
import json
import os
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from arq import create_pool
from arq.jobs import Job, JobStatus
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.agents.chat_agent import run_repo_chat
from app.db import get_repo_by_id, init_db, update_repo_index_status, upsert_repo
from app.github import (
    create_branch,
    get_branch_sha,
    get_repo_info,
    open_draft_pr,
    parse_github_repo_url,
    upsert_file,
)
from app.mcp.repo_server import _is_safe_repo_path
from app.security import verify_github_signature
from app.worker import get_redis_settings

load_dotenv()

STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"
STATIC_404_PATH = Path(__file__).resolve().parent / "static" / "404.html"


class IndexRepoRequest(BaseModel):
    url: str = Field(min_length=1, max_length=300)
    force: bool = False


class ChatRequest(BaseModel):
    repo_id: int = Field(ge=1)
    question: str = Field(min_length=1, max_length=1000)


class FixRequest(BaseModel):
    repo_id: int = Field(ge=1)
    instruction: str = Field(min_length=5, max_length=1500)
    issue_number: int | None = Field(default=None, ge=1)
    preview_only: bool = True


class FixEditItem(BaseModel):
    path: str = Field(min_length=1)
    content: str


class OpenDraftPRRequest(BaseModel):
    repo_id: int = Field(ge=1)
    summary: str = Field(min_length=1, max_length=1000)
    edits: list[FixEditItem] = Field(min_length=1, max_length=10)
    test_output: str = ""
    attempts: int = 1
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


FIX_TRIGGER_RE = re.compile(r"@prikshak\s+fix\b", re.IGNORECASE)

# Supported GitHub events and the actions PRikshak responds to.
SUPPORTED_ACTIONS: dict[str, set[str]] = {
    "issues": {"opened", "edited", "reopened"},
    "pull_request": {"opened", "synchronize", "reopened"},
}

DEDUP_TTL_SECONDS = 86_400  # 24 hours


# Return the workflow route for supported GitHub events, or None to ignore.
def classify_event(event: str, payload: dict) -> str | None:
    if event == "push":
        return "index"

    action = payload.get("action")
    if event in {"installation", "installation_repositories"} and action in {"created", "added", "new_permissions_accepted"}:
        return "install"

    if event == "issue_comment" and action == "created":
        sender = payload.get("sender") or {}
        if sender.get("type") == "Bot":
            return None
        issue = payload.get("issue") or {}
        if "pull_request" in issue:
            return None
        comment_body = (payload.get("comment") or {}).get("body", "")
        if FIX_TRIGGER_RE.search(comment_body):
            return "fix"
        return None

    if event in SUPPORTED_ACTIONS and action in SUPPORTED_ACTIONS[event]:
        return "triage" if event == "issues" else "review"

    return None


# Initialize Neon DB schema and shared arq Redis pool on startup.
@asynccontextmanager
async def lifespan(application: FastAPI):
    await asyncio.to_thread(init_db)
    application.state.redis_pool = await create_pool(get_redis_settings())
    try:
        yield
    finally:
        await application.state.redis_pool.aclose()


app = FastAPI(title="PRikshak", lifespan=lifespan)


@app.exception_handler(StarletteHTTPException)
async def custom_http_exception_handler(request: Request, exc: StarletteHTTPException):
    path = request.url.path
    if exc.status_code == status.HTTP_404_NOT_FOUND and not path.startswith("/api/") and path != "/webhook":
        if STATIC_404_PATH.exists():
            return FileResponse(STATIC_404_PATH, status_code=status.HTTP_404_NOT_FOUND)
        return HTMLResponse("<h1>404 Not Found</h1>", status_code=status.HTTP_404_NOT_FOUND)
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.get("/")
async def home():
    return RedirectResponse(url="/chat", status_code=status.HTTP_307_TEMPORARY_REDIRECT)


@app.get("/health")
async def health():
    return {"message": "server is running"}


@app.get("/chat")
async def chat_ui():
    if not STATIC_INDEX_PATH.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat UI file not found",
        )
    return FileResponse(STATIC_INDEX_PATH)


@app.post("/api/repos/index", status_code=status.HTTP_202_ACCEPTED)
async def api_index_repo(body: IndexRepoRequest, request: Request):
    try:
        full_name = parse_github_repo_url(body.url)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    try:
        info = await get_repo_info(full_name, installation_id=None)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Repository not found or is private",
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"GitHub API error: {exc.response.status_code}",
        ) from exc

    github_id = info.get("id")
    repo_db_id = await asyncio.to_thread(upsert_repo, github_id, full_name, None)

    # Reuse already-indexed repos
    if not body.force:
        existing = await asyncio.to_thread(get_repo_by_id, repo_db_id)
        cfg = existing["config_json"] if existing else {}
        if cfg.get("index_status") == "ready" and cfg.get("chunks_stored", 0) > 0:
            return {
                "repo_id": repo_db_id,
                "full_name": full_name,
                "status": "ready",
                "cached": True,
                "can_fix": bool(existing and existing.get("installation_id")),
                "files_scanned": cfg.get("files_scanned", 0),
                "chunks_stored": cfg.get("chunks_stored", 0),
                "description": info.get("description") or cfg.get("description", ""),
                "stars": int(info.get("stargazers_count", cfg.get("stars", 0))),
                "forks": int(info.get("forks_count", cfg.get("forks", 0))),
            }

    await asyncio.to_thread(
        update_repo_index_status,
        repo_db_id,
        "queued",
        details={
            "index_error": None,
            "description": info.get("description") or "",
            "stars": int(info.get("stargazers_count", 0)),
            "forks": int(info.get("forks_count", 0)),
        },
    )

    redis = request.app.state.redis_pool
    job = await redis.enqueue_job("index_public_repo", repo_db_id, full_name)
    return {
        "repo_id": repo_db_id,
        "full_name": full_name,
        "status": "queued",
        "can_fix": bool((await asyncio.to_thread(get_repo_by_id, repo_db_id) or {}).get("installation_id")),
        "job_id": job.job_id if job else None,
        "description": info.get("description") or "",
        "stars": int(info.get("stargazers_count", 0)),
        "forks": int(info.get("forks_count", 0)),
    }


@app.get("/api/repos/{repo_id}/status")
async def api_repo_status(repo_id: int):
    repo = await asyncio.to_thread(get_repo_by_id, repo_id)
    if not repo:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Repository not found")

    cfg = repo["config_json"]
    default_status = "ready" if repo["last_indexed_at"] else "queued"
    return {
        "repo_id": repo["id"],
        "full_name": repo["full_name"],
        "status": cfg.get("index_status", default_status),
        "can_fix": bool(repo.get("installation_id")),
        "files_scanned": cfg.get("files_scanned", 0),
        "chunks_stored": cfg.get("chunks_stored", 0),
        "last_indexed_at": repo["last_indexed_at"],
        "description": cfg.get("description", ""),
        "stars": cfg.get("stars", 0),
        "forks": cfg.get("forks", 0),
        "error": cfg.get("index_error"),
    }


@app.post("/api/fix", status_code=status.HTTP_202_ACCEPTED)
async def api_fix_repo(body: FixRequest, request: Request):
    expected_code = os.getenv("FIX_API_PASSCODE", "").strip()
    if expected_code:
        provided = request.headers.get("X-Fix-Passcode", "")
        if not hmac.compare_digest(provided, expected_code):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid fix passcode.")

    repo = await asyncio.to_thread(get_repo_by_id, body.repo_id)
    if not repo:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Repository not found")

    installation_id = repo.get("installation_id")
    if not installation_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="PRikshak GitHub App must be installed on this repo to open Draft PRs.",
        )

    redis = request.app.state.redis_pool
    job = await redis.enqueue_job(
        "run_direct_fix",
        repo["full_name"],
        installation_id,
        body.instruction.strip(),
        body.preview_only,
        body.issue_number,
    )
    return {
        "status": "queued",
        "repo": repo["full_name"],
        "job_id": job.job_id if job else None,
    }


@app.post("/api/fix/pr")
async def api_open_fix_draft_pr(body: OpenDraftPRRequest, request: Request):
    expected_code = os.getenv("FIX_API_PASSCODE", "").strip()
    if expected_code:
        provided = request.headers.get("X-Fix-Passcode", "")
        if not hmac.compare_digest(provided, expected_code):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid fix passcode.")

    repo = await asyncio.to_thread(get_repo_by_id, body.repo_id)
    if not repo:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Repository not found")

    installation_id = repo.get("installation_id")
    if not installation_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="PRikshak GitHub App must be installed on this repo to open Draft PRs.",
        )

    safe_edits = [e for e in body.edits if _is_safe_repo_path(e.path)]
    if not safe_edits:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No safe edits to commit.")

    repo_name = repo["full_name"]
    info = await get_repo_info(repo_name, installation_id)
    base_branch = info.get("default_branch", "main")
    base_sha = await get_branch_sha(repo_name, base_branch, installation_id)
    branch_name = f"prikshak/task-{uuid.uuid4().hex[:6]}"
    await create_branch(repo_name, branch_name, base_sha, installation_id)

    for edit in safe_edits:
        await upsert_file(
            repo_name,
            edit.path,
            edit.content,
            "feat: apply PRikshak sandbox-verified changes",
            branch_name,
            installation_id,
        )

    changed_files = ", ".join(f"`{e.path}`" for e in safe_edits)
    pr_body = (
        "### PRikshak Sandboxed Fix (Draft)\n\n"
        f"{body.summary}\n\n"
        f"**Attempts:** `{body.attempts}` | **Confidence:** `{body.confidence:.2f}`\n"
        f"**Files changed:** {changed_files}\n\n"
        f"**Sandbox test output:**\n```\n{body.test_output[:1200]}\n```\n\n"
        "> _Opened as a Draft PR from `/chat` for human review. Never auto-merged._"
    )
    pr = await open_draft_pr(
        repo_name,
        f"Draft: {body.summary[:68]}",
        pr_body,
        branch_name,
        base_branch,
        installation_id,
    )
    return {"pr_url": pr.get("html_url", ""), "branch": branch_name}


@app.get("/api/fix/{job_id}")
async def api_fix_status(job_id: str, request: Request):
    redis = request.app.state.redis_pool
    job = Job(job_id, redis=redis)
    job_status = await job.status()
    if job_status == JobStatus.complete:
        info = await job.result_info()
        if info and info.success:
            return {"status": "complete", "result": info.result}
        err = str(info.result) if info else "Fix job failed."
        return {"status": "failed", "error": err}
    if job_status == JobStatus.not_found:
        return {"status": "not_found", "error": "Fix job not found."}
    return {"status": job_status.value}


@app.post("/api/chat")
async def api_chat(body: ChatRequest):
    repo = await asyncio.to_thread(get_repo_by_id, body.repo_id)
    if not repo:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Repository not found")

    result = await run_repo_chat(
        repo["full_name"],
        body.question,
        installation_id=repo["installation_id"],
    )
    return {
        "repo_id": repo["id"],
        "full_name": repo["full_name"],
        **result,
    }


@app.post("/webhook", status_code=status.HTTP_202_ACCEPTED)
async def github_webhook(request: Request):
    # 1. Read raw bytes first (re-serializing JSON breaks HMAC signatures).
    body = await request.body()
    secret = os.getenv("GITHUB_WEBHOOK_SECRET", "")
    if not secret:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="GITHUB_WEBHOOK_SECRET is not configured",
        )

    # 2. Verify X-Hub-Signature-256 header.
    signature = request.headers.get("X-Hub-Signature-256")
    if not verify_github_signature(body, signature, secret):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid webhook signature",
        )

    # 3. Parse JSON body and extract GitHub delivery metadata.
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid JSON payload",
        ) from exc

    event = request.headers.get("X-GitHub-Event", "unknown")
    delivery_id = request.headers.get("X-GitHub-Delivery", "")

    if event == "ping":
        return {"status": "pong", "delivery_id": delivery_id}

    # 4. Filter out events/actions we don't process.
    route = classify_event(event, payload)
    if route is None:
        return {
            "status": "ignored",
            "event": event,
            "action": payload.get("action"),
            "delivery_id": delivery_id,
        }

    # 5. Deduplicate using X-GitHub-Delivery so retries never run twice.
    redis = request.app.state.redis_pool
    if delivery_id:
        is_new = await redis.set(
            f"gh:delivery:{delivery_id}",
            "1",
            ex=DEDUP_TTL_SECONDS,
            nx=True,
        )
        if not is_new:
            return {"status": "duplicate", "delivery_id": delivery_id}

    # 6. Enqueue background job in arq and return <10s.
    job = await redis.enqueue_job(
        "process_github_event",
        delivery_id or f"anon-{os.urandom(4).hex()}",
        route,
        event,
        payload,
    )
    repo_name = payload.get("repository", {}).get("full_name", "unknown")
    return {
        "status": "queued",
        "job_id": job.job_id if job else None,
        "route": route,
        "event": event,
        "action": payload.get("action"),
        "repo": repo_name,
        "delivery_id": delivery_id,
    }
