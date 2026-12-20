import json
import os
from typing import Any

import psycopg
from dotenv import load_dotenv

load_dotenv()

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS repos (
    id SERIAL PRIMARY KEY,
    github_id BIGINT UNIQUE,
    full_name TEXT NOT NULL UNIQUE,
    installation_id BIGINT,
    config_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    last_indexed_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS events (
    id SERIAL PRIMARY KEY,
    repo_full_name TEXT NOT NULL,
    delivery_id TEXT NOT NULL UNIQUE,
    event_type TEXT NOT NULL,
    action TEXT,
    route TEXT NOT NULL,
    payload_json JSONB NOT NULL,
    received_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS code_chunks (
    id SERIAL PRIMARY KEY,
    repo_id INTEGER NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    symbol_name TEXT,
    chunk_type TEXT,
    start_line INTEGER,
    end_line INTEGER,
    content TEXT NOT NULL,
    embedding vector(768)
);

CREATE TABLE IF NOT EXISTS runs (
    id SERIAL PRIMARY KEY,
    event_id INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    workflow TEXT NOT NULL,
    status TEXT NOT NULL,
    model_tier TEXT,
    prompt_ver TEXT,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    cost_usd NUMERIC(10, 6) NOT NULL DEFAULT 0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    trace_id TEXT,
    result_json JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


# Read DATABASE_URL from environment.
def get_database_url() -> str:
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError("DATABASE_URL is not configured in .env")
    return url


# Create pgvector extension and core PRikshak tables if missing.
def init_db() -> None:
    with psycopg.connect(get_database_url()) as conn:
        with conn.cursor() as cur:
            cur.execute(SCHEMA_SQL)
        conn.commit()


# Insert or update a GitHub repository row without duplicating existing entries.
def upsert_repo(github_id: int, full_name: str, installation_id: int | None) -> int:
    with psycopg.connect(get_database_url()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO repos (github_id, full_name, installation_id)
                VALUES (%s, %s, %s)
                ON CONFLICT (full_name) DO UPDATE
                SET github_id = COALESCE(EXCLUDED.github_id, repos.github_id),
                    installation_id = COALESCE(EXCLUDED.installation_id, repos.installation_id)
                RETURNING id
                """,
                (github_id, full_name, installation_id),
            )
            repo_id = cur.fetchone()[0]
        conn.commit()
        return repo_id


# Insert a webhook event (idempotent on delivery_id) and create a running run row.
def record_event_and_run(
    delivery_id: str,
    event_type: str,
    action: str | None,
    route: str,
    repo_full_name: str,
    payload: dict[str, Any],
) -> tuple[int | None, int | None]:
    with psycopg.connect(get_database_url()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO events (repo_full_name, delivery_id, event_type, action, route, payload_json)
                VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (delivery_id) DO NOTHING
                RETURNING id
                """,
                (repo_full_name, delivery_id, event_type, action, route, json.dumps(payload)),
            )
            row = cur.fetchone()
            if row is None:
                conn.commit()
                return None, None

            event_id = row[0]
            cur.execute(
                """
                INSERT INTO runs (event_id, workflow, status)
                VALUES (%s, %s, 'running')
                RETURNING id
                """,
                (event_id, route),
            )
            run_id = cur.fetchone()[0]
        conn.commit()
        return event_id, run_id


# Update a run row with its final status, output, and latency.
def complete_run(
    run_id: int,
    status: str,
    result: dict[str, Any],
    latency_ms: int,
) -> None:
    with psycopg.connect(get_database_url()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE runs
                SET status = %s,
                    result_json = %s::jsonb,
                    latency_ms = %s
                WHERE id = %s
                """,
                (status, json.dumps(result), latency_ms, run_id),
            )
        conn.commit()


# Fetch a repository row by internal database id.
def get_repo_by_id(repo_id: int) -> dict[str, Any] | None:
    with psycopg.connect(get_database_url()) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, github_id, full_name, installation_id, config_json, last_indexed_at
            FROM repos
            WHERE id = %s
            """,
            (repo_id,),
        )
        row = cur.fetchone()
    if not row:
        return None
    return {
        "id": row[0],
        "github_id": row[1],
        "full_name": row[2],
        "installation_id": row[3],
        "config_json": row[4] or {},
        "last_indexed_at": row[5].isoformat() if row[5] else None,
    }


# Merge public indexing status and stats into repos.config_json.
def update_repo_index_status(
    repo_id: int,
    index_status: str,
    *,
    details: dict[str, Any] | None = None,
) -> None:
    patch: dict[str, Any] = {"index_status": index_status}
    if details:
        patch.update(details)
    with psycopg.connect(get_database_url()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE repos
                SET config_json = COALESCE(config_json, '{}'::jsonb) || %s::jsonb
                WHERE id = %s
                """,
                (json.dumps(patch), repo_id),
            )
        conn.commit()
