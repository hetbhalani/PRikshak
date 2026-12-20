import asyncio
import os
import time
from typing import Any, ClassVar

from arq.connections import RedisSettings
from dotenv import load_dotenv

from app.agents.review_agent import run_pr_review
from app.agents.triage_agent import run_triage
from app.db import complete_run, record_event_and_run, update_repo_index_status, upsert_repo
from app.github import add_issue_labels, post_issue_comment, post_pr_review
from app.indexing.indexer import index_repository

load_dotenv()


# Build arq RedisSettings from REDIS_URL (with TLS for Upstash).
def get_redis_settings() -> RedisSettings:
    url = os.getenv("REDIS_URL", "redis://localhost:6379/0").strip()
    if url.startswith("redis://") and "upstash.io" in url:
        url = url.replace("redis://", "rediss://", 1)
    return RedisSettings.from_dsn(url)


# Save newly installed repositories into Neon Postgres and trigger initial indexing.
async def _handle_install(payload: dict[str, Any]) -> dict[str, Any]:
    installation_id = payload.get("installation", {}).get("id")
    repos = payload.get("repositories") or payload.get("repositories_added") or []
    saved: list[str] = []
    indexed: list[str] = []
    for repo in repos:
        full_name = repo.get("full_name")
        github_id = repo.get("id")
        if full_name and github_id:
            repo_db_id = await asyncio.to_thread(upsert_repo, github_id, full_name, installation_id)
            saved.append(full_name)
            # Trigger initial indexing for each newly installed repo.
            if installation_id:
                try:
                    await index_repository(full_name, repo_db_id, installation_id)
                    indexed.append(full_name)
                except Exception as exc:
                    print(f"[worker] initial indexing failed for {full_name}: {exc}")
    return {"route": "install", "saved_repos": saved, "indexed_repos": indexed}


# Fetch initial GitHub context for triage, review, index, or install jobs.
async def _handle_event(route: str, event: str, payload: dict[str, Any]) -> dict[str, Any]:
    if route == "install":
        return await _handle_install(payload)

    repo = payload.get("repository", {})
    repo_name = repo.get("full_name", "unknown")
    repo_id = repo.get("id")
    installation_id = payload.get("installation", {}).get("id")

    if repo_id and repo_name != "unknown":
        await asyncio.to_thread(upsert_repo, repo_id, repo_name, installation_id)

    summary: dict[str, Any] = {
        "route": route,
        "event": event,
        "action": payload.get("action"),
        "repo": repo_name,
    }

    if not installation_id or repo_name == "unknown":
        return summary

    if route == "triage":
        issue_number = payload.get("issue", {}).get("number")
        if issue_number:
            triage = await run_triage(repo_name, issue_number, installation_id)
            if triage["labels"]:
                await add_issue_labels(repo_name, issue_number, triage["labels"], installation_id)
            await post_issue_comment(repo_name, issue_number, triage["comment_body"], installation_id)
            summary["issue_number"] = issue_number
            summary["labels"] = triage["labels"]
            summary["severity"] = triage["severity"]
            summary["duplicate_of"] = triage["duplicate_of"]
            summary["confidence"] = triage["confidence"]
    elif route == "review":
        pr_number = payload.get("pull_request", {}).get("number")
        if pr_number:
            review = await run_pr_review(repo_name, pr_number, installation_id)
            await post_pr_review(
                repo_name,
                pr_number,
                review["review_body"],
                review["inline_comments"],
                installation_id,
            )
            summary["pr_number"] = pr_number
            summary["confidence"] = review["confidence"]
            summary["inline_comments"] = len(review["inline_comments"])
    elif route == "index":
        # Re-index the repository code on every push.
        repo_db_id = await asyncio.to_thread(upsert_repo, repo_id, repo_name, installation_id)
        result = await index_repository(repo_name, repo_db_id, installation_id)
        summary.update(result)

    return summary


# Process a queued GitHub webhook event in the background.
async def process_github_event(
    ctx: dict[str, Any],
    delivery_id: str,
    route: str,
    event: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    start = time.perf_counter()
    repo_name = payload.get("repository", {}).get("full_name", "unknown")
    action = payload.get("action")

    event_id, run_id = await asyncio.to_thread(
        record_event_and_run,
        delivery_id,
        event,
        action,
        route,
        repo_name,
        payload,
    )

    if event_id is None or run_id is None:
        print(f"[worker] skipped duplicate delivery_id={delivery_id}")
        return {"status": "duplicate", "delivery_id": delivery_id}

    try:
        result = await _handle_event(route, event, payload)
        latency_ms = int((time.perf_counter() - start) * 1000)
        await asyncio.to_thread(complete_run, run_id, "completed", result, latency_ms)
        print(f"[worker] completed run_id={run_id} route={route} repo={repo_name} ({latency_ms}ms)")
        return {"status": "completed", "run_id": run_id, **result}
    except Exception as exc:
        latency_ms = int((time.perf_counter() - start) * 1000)
        await asyncio.to_thread(
            complete_run,
            run_id,
            "failed",
            {"error": str(exc)},
            latency_ms,
        )
        raise


# Index a public repository pasted into the Repo Chat UI.
async def index_public_repo(
    ctx: dict[str, Any],
    repo_db_id: int,
    repo_full_name: str,
) -> dict[str, Any]:
    await asyncio.to_thread(update_repo_index_status, repo_db_id, "indexing", details={"index_error": None})
    try:
        result = await index_repository(repo_full_name, repo_db_id, installation_id=None)
        await asyncio.to_thread(
            update_repo_index_status,
            repo_db_id,
            "ready",
            details={
                "files_scanned": result.get("files_scanned", 0),
                "chunks_stored": result.get("chunks_stored", 0),
                "index_note": result.get("reason"),
            },
        )
        print(f"[worker] indexed public repo={repo_full_name} chunks={result.get('chunks_stored', 0)}")
        return result
    except Exception as exc:
        await asyncio.to_thread(
            update_repo_index_status,
            repo_db_id,
            "failed",
            details={"index_error": str(exc)},
        )
        print(f"[worker] public indexing failed for {repo_full_name}: {exc}")
        raise


# arq worker settings.
class WorkerSettings:
    functions: ClassVar[list[Any]] = [process_github_event, index_public_repo]
    redis_settings = get_redis_settings()
    poll_delay = 1.0  # Gentle polling interval for Upstash free tier
    max_tries = 3
