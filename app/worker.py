import asyncio
import os
import time
from typing import Any, ClassVar

from arq.connections import RedisSettings
from dotenv import load_dotenv

from app.db import complete_run, record_event_and_run

load_dotenv()


def get_redis_settings() -> RedisSettings:
    url = os.getenv("REDIS_URL", "redis://localhost:6379/0").strip()
    if url.startswith("redis://") and "upstash.io" in url:
        url = url.replace("redis://", "rediss://", 1)
    return RedisSettings.from_dsn(url)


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
        # Next steps will plug LangGraph agents + MCP servers here.
        result = {
            "route": route,
            "event": event,
            "action": action,
            "repo": repo_name,
            "message": f"Processed {route} job for {repo_name}",
        }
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


class WorkerSettings:

    functions: ClassVar[list[Any]] = [process_github_event]
    redis_settings = get_redis_settings()
    poll_delay = 1.0  # Gentle polling interval for Upstash free tier
    max_tries = 3
