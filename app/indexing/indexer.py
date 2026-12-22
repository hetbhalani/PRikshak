import asyncio
import hashlib
import json

import psycopg

from app.db import get_database_url
from app.github import _request, _resolve_token, get_file_content
from app.indexing.chunker import chunk_files
from app.indexing.embeddings import embed_texts

MAX_PYTHON_FILES = 150


# Fetch the file tree of a repository's default branch from GitHub.
async def _list_repo_files(
    repo_full_name: str,
    installation_id: int | None = None,
    ref: str = "HEAD",
) -> list[dict]:
    token = await _resolve_token(installation_id)
    resp = await _request(
        "GET",
        f"/repos/{repo_full_name}/git/trees/{ref}",
        token,
        params={"recursive": "1"},
    )
    return resp.json().get("tree", [])


# Filter the file tree to only high-signal Python source files (skip venvs/generated files and cap count).
def _filter_python_files(tree: list[dict], max_files: int = MAX_PYTHON_FILES) -> list[str]:
    skip_prefixes = (".venv/", "venv/", "node_modules/", "__pycache__/", ".git/", "migrations/")
    skip_suffixes = ("_pb2.py", "_pb2_grpc.py", ".min.py")
    paths: list[str] = []
    for item in tree:
        if item.get("type") != "blob":
            continue
        path = item.get("path", "")
        if not path.endswith(".py"):
            continue
        if any(path.startswith(prefix) for prefix in skip_prefixes) or "/migrations/" in path:
            continue
        if path.endswith(skip_suffixes):
            continue
        paths.append(path)
        if len(paths) >= max_files:
            break
    return paths


# Drop duplicate chunks with identical normalized content before embedding.
def _dedupe_chunks(chunks: list[dict]) -> list[dict]:
    seen: set[str] = set()
    unique: list[dict] = []
    for chunk in chunks:
        digest = hashlib.sha256(chunk.get("content", "").strip().encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        unique.append(chunk)
    return unique


# Download the content of multiple Python files from a repository.
async def _fetch_file_contents(
    repo_full_name: str,
    file_paths: list[str],
    installation_id: int | None = None,
) -> dict[str, str]:
    contents: dict[str, str] = {}
    for path in file_paths:
        try:
            source = await get_file_content(repo_full_name, path, installation_id)
            if source:
                contents[path] = source
        except Exception:
            # Skip files that can't be read (binary, too large, etc).
            continue
    return contents


# Delete all existing code chunks for a repo before re-indexing.
def _clear_repo_chunks(repo_id: int) -> None:
    with psycopg.connect(get_database_url()) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM code_chunks WHERE repo_id = %s", (repo_id,))
        conn.commit()


# Store parsed code chunks with their embeddings into Neon Postgres.
def _store_chunks(repo_id: int, chunks: list[dict], embeddings: list[list[float]]) -> int:
    with psycopg.connect(get_database_url()) as conn:
        with conn.cursor() as cur:
            for chunk, embedding in zip(chunks, embeddings):
                cur.execute(
                    """
                    INSERT INTO code_chunks (repo_id, path, symbol_name, chunk_type, start_line, end_line, content, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)
                    """,
                    (
                        repo_id,
                        chunk["path"],
                        chunk["symbol_name"],
                        chunk["chunk_type"],
                        chunk["start_line"],
                        chunk["end_line"],
                        chunk["content"],
                        json.dumps(embedding),
                    ),
                )
        conn.commit()
    return len(chunks)


# Update the last_indexed_at timestamp for a repository.
def _mark_repo_indexed(repo_id: int) -> None:
    with psycopg.connect(get_database_url()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE repos SET last_indexed_at = NOW() WHERE id = %s",
                (repo_id,),
            )
        conn.commit()


# Full indexing pipeline: fetch files → chunk with tree-sitter → embed → store.
async def index_repository(
    repo_full_name: str,
    repo_id: int,
    installation_id: int | None = None,
    *,
    max_files: int = MAX_PYTHON_FILES,
) -> dict:
    # 1. List all files in the repo.
    tree = await _list_repo_files(repo_full_name, installation_id)
    python_files = _filter_python_files(tree, max_files=max_files)

    if not python_files:
        return {"status": "skipped", "reason": "no Python files found", "repo": repo_full_name}

    # 2. Download file contents.
    file_contents = await _fetch_file_contents(repo_full_name, python_files, installation_id)

    if not file_contents:
        return {"status": "skipped", "reason": "no readable Python files", "repo": repo_full_name}

    # 3. Parse into AST chunks with tree-sitter and deduplicate identical content.
    chunks = _dedupe_chunks(chunk_files(file_contents))

    if not chunks:
        return {"status": "skipped", "reason": "no parseable chunks", "repo": repo_full_name}

    # 4. Generate embeddings for all chunks.
    chunk_texts = [c["content"] for c in chunks]
    embeddings = await asyncio.to_thread(embed_texts, chunk_texts)

    # 5. Clear old chunks and store new ones.
    await asyncio.to_thread(_clear_repo_chunks, repo_id)
    stored = await asyncio.to_thread(_store_chunks, repo_id, chunks, embeddings)
    await asyncio.to_thread(_mark_repo_indexed, repo_id)

    return {
        "status": "indexed",
        "repo": repo_full_name,
        "files_scanned": len(file_contents),
        "chunks_stored": stored,
    }
