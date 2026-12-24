import asyncio
import difflib
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, ClassVar

from arq.connections import RedisSettings
from dotenv import load_dotenv

from app.agents.fixer_agent import run_fixer
from app.agents.review_agent import run_pr_review
from app.agents.triage_agent import run_triage
from app.db import complete_run, record_event_and_run, update_repo_index_status, upsert_repo
from app.github import (
    add_issue_labels,
    create_branch,
    download_repo_snapshot,
    get_branch_sha,
    get_repo_info,
    open_draft_pr,
    post_issue_comment,
    post_pr_review,
    upsert_file,
)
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


# Build a readable unified diff between snapshot originals and proposed edits.
def _build_unified_diff(snap_dir: str, edits: list[dict[str, str]]) -> str:
    root = Path(snap_dir).resolve()
    chunks: list[str] = []
    for edit in edits:
        rel = edit.get("path", "")
        target = (root / rel).resolve()
        before = (
            target.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            if root in target.parents and target.is_file()
            else []
        )
        after = edit.get("content", "").splitlines(keepends=True)
        diff = difflib.unified_diff(before, after, fromfile=f"a/{rel}", tofile=f"b/{rel}")
        chunks.append("".join(diff))
    return "\n".join(c for c in chunks if c).strip()


# Run the sandboxed Fixer Agent and optionally open a Draft PR if tests pass.
async def _handle_fix(
    repo_name: str,
    installation_id: int,
    *,
    issue_number: int | None = None,
    instruction: str | None = None,
    preview_only: bool = False,
) -> dict[str, Any]:
    info = await get_repo_info(repo_name, installation_id)
    base_branch = info.get("default_branch", "main")

    with tempfile.TemporaryDirectory(prefix="prikshak_snap_") as snap_dir:
        await download_repo_snapshot(repo_name, snap_dir, installation_id, ref=base_branch)
        fix = await run_fixer(
            repo_name,
            issue_number,
            snap_dir,
            installation_id,
            instruction=instruction,
        )
        diff_text = _build_unified_diff(snap_dir, fix["edits"]) if fix["edits"] else ""

    if preview_only:
        return {
            "status": "preview",
            "passed": bool(fix["passed"]),
            "attempts": fix["attempts"],
            "confidence": fix["confidence"],
            "summary": fix["summary"],
            "edits": fix["edits"],
            "diff": diff_text,
            "test_stdout": fix["test_result"].get("stdout", "")[:1200],
            "test_stderr": fix["test_result"].get("stderr", "")[:800],
        }

    if not (fix["passed"] and fix["edits"]):
        if issue_number is not None:
            reason = (fix["test_result"].get("stderr") or fix["test_result"].get("stdout") or "Tests did not pass.")[:800]
            await post_issue_comment(
                repo_name,
                issue_number,
                (
                    "### PRikshak Fixer\n\n"
                    f"Attempted `{fix['attempts']}` sandboxed fix pass(es), but could not produce a passing patch.\n\n"
                    f"**Summary:** {fix['summary']}\n\n```\n{reason}\n```"
                ),
                installation_id,
            )
        return {"status": "failed_tests", "passed": False, "attempts": fix["attempts"], "summary": fix["summary"]}

    short_id = uuid.uuid4().hex[:6]
    branch_name = f"prikshak/fix-issue-{issue_number}" if issue_number is not None else f"prikshak/task-{short_id}"
    base_sha = await get_branch_sha(repo_name, base_branch, installation_id)
    await create_branch(repo_name, branch_name, base_sha, installation_id)

    commit_msg = (
        f"fix: address issue #{issue_number} (PRikshak sandbox verified)"
        if issue_number is not None
        else "feat: apply PRikshak sandbox-verified changes"
    )
    for edit in fix["edits"]:
        await upsert_file(repo_name, edit["path"], edit["content"], commit_msg, branch_name, installation_id)

    pr_title = f"Draft fix for #{issue_number}: {fix['summary'][:60]}" if issue_number is not None else f"Draft: {fix['summary'][:68]}"
    closes_line = f"\n\nFixes #{issue_number}" if issue_number is not None else ""
    changed_files = ", ".join(f"`{e['path']}`" for e in fix["edits"])
    pr_body = (
        "### PRikshak Sandboxed Fix (Draft)\n\n"
        f"{fix['summary']}{closes_line}\n\n"
        f"**Attempts:** `{fix['attempts']}` | **Confidence:** `{fix['confidence']:.2f}`\n"
        f"**Files changed:** {changed_files}\n\n"
        f"**Sandbox test output:**\n```\n{fix['test_result'].get('stdout', '')[:1200]}\n```\n\n"
        "> _Opened as a Draft PR for human review. Never auto-merged._"
    )
    pr = await open_draft_pr(repo_name, pr_title, pr_body, branch_name, base_branch, installation_id)
    pr_url = pr.get("html_url", "")

    if issue_number is not None and pr_url:
        await post_issue_comment(
            repo_name,
            issue_number,
            f"### PRikshak Fixer\n\nTests passed in the Docker sandbox! Opened a Draft PR for review:\n{pr_url}",
            installation_id,
        )

    return {"status": "draft_pr_opened", "passed": True, "branch": branch_name, "pr_url": pr_url, "attempts": fix["attempts"]}


# Run a direct prompt-driven coding task from the /api/fix endpoint.
async def run_direct_fix(
    ctx: dict[str, Any],
    repo_full_name: str,
    installation_id: int,
    instruction: str,
    preview_only: bool = False,
    issue_number: int | None = None,
) -> dict[str, Any]:
    return await _handle_fix(
        repo_full_name,
        installation_id,
        issue_number=issue_number,
        instruction=None if issue_number is not None else instruction,
        preview_only=preview_only,
    )


# Fetch initial GitHub context for triage, review, index, install, or fix jobs.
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
    elif route == "fix":
        issue_number = payload.get("issue", {}).get("number")
        if issue_number:
            fix_res = await _handle_fix(repo_name, installation_id, issue_number=issue_number)
            summary.update(fix_res)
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
    functions: ClassVar[list[Any]] = [process_github_event, index_public_repo, run_direct_fix]
    redis_settings = get_redis_settings()
    poll_delay = 1.0  # Gentle polling interval (local Redis on EC2 has unlimited requests)
    max_tries = 3
