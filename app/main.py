import asyncio
import json
import os
from contextlib import asynccontextmanager

from arq import create_pool
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, status

from app.db import init_db
from app.security import verify_github_signature
from app.worker import get_redis_settings

load_dotenv()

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


@app.get("/")
async def home():
    return {"message": "server is running"}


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
