import asyncio
import json
import re

import psycopg
from rank_bm25 import BM25Okapi

from app.db import get_database_url
from app.indexing.embeddings import embed_query

_TOKEN_RE = re.compile(r"\w+")


# Fetch all code chunks for a repository from the database.
def _fetch_all_chunks(repo_id: int) -> list[dict]:
    with psycopg.connect(get_database_url()) as conn, conn.cursor() as cur:
        cur.execute(
            """
                SELECT id, path, symbol_name, chunk_type, start_line, end_line, content
                FROM code_chunks
                WHERE repo_id = %s
                ORDER BY id
                """,
            (repo_id,),
        )
        rows = cur.fetchall()
    return [
        {
            "id": r[0],
            "path": r[1],
            "symbol_name": r[2],
            "chunk_type": r[3],
            "start_line": r[4],
            "end_line": r[5],
            "content": r[6],
        }
        for r in rows
    ]


# Split text into lowercase words, keeping snake_case identifiers whole.
def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


# Run BM25 keyword search over code chunks and return ranked chunk IDs with scores.
def _bm25_search(chunks: list[dict], query: str, top_k: int = 10) -> list[tuple[int, float]]:
    if not chunks:
        return []

    # Tokenize each chunk's content by splitting on whitespace and punctuation.
    tokenized_corpus = [_tokenize(c["content"]) for c in chunks]
    if not any(tokenized_corpus):
        return []
    bm25 = BM25Okapi(tokenized_corpus)

    tokenized_query = _tokenize(query)
    scores = bm25.get_scores(tokenized_query)

    # Pair chunk IDs with scores and sort descending.
    scored = [(chunks[i]["id"], float(scores[i])) for i in range(len(chunks))]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


# Run pgvector cosine similarity search and return ranked chunk IDs with scores.
def _vector_search(repo_id: int, query_embedding: list[float], top_k: int = 10) -> list[tuple[int, float]]:
    with psycopg.connect(get_database_url()) as conn, conn.cursor() as cur:
        cur.execute(
            """
                SELECT id, 1 - (embedding <=> %s::vector) AS similarity
                FROM code_chunks
                WHERE repo_id = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
            (json.dumps(query_embedding), repo_id, json.dumps(query_embedding), top_k),
        )
        return [(row[0], float(row[1])) for row in cur.fetchall()]


# Merge BM25 and vector results using Reciprocal Rank Fusion (k=60).
def _reciprocal_rank_fusion(
    bm25_results: list[tuple[int, float]],
    vector_results: list[tuple[int, float]],
    k: int = 60,
) -> list[int]:
    rrf_scores: dict[int, float] = {}

    for rank, (chunk_id, _score) in enumerate(bm25_results):
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1.0 / (k + rank + 1)

    for rank, (chunk_id, _score) in enumerate(vector_results):
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1.0 / (k + rank + 1)

    # Sort by combined RRF score descending.
    sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)
    return sorted_ids


# Full hybrid search: BM25 keyword matching + pgvector semantic search, fused with RRF.
async def hybrid_search(repo_id: int, query: str, top_k: int = 5) -> list[dict]:
    # 1. Fetch all chunks for BM25 (runs in-memory).
    all_chunks = await asyncio.to_thread(_fetch_all_chunks, repo_id)
    if not all_chunks:
        return []

    # 2. Run BM25 keyword search.
    bm25_results = await asyncio.to_thread(_bm25_search, all_chunks, query, top_k * 2)

    # 3. Generate query embedding and run vector search.
    query_embedding = await asyncio.to_thread(embed_query, query)
    vector_results = await asyncio.to_thread(_vector_search, repo_id, query_embedding, top_k * 2)

    # 4. Fuse results with RRF.
    fused_ids = _reciprocal_rank_fusion(bm25_results, vector_results)

    # 5. Return top-k chunks in fused order.
    chunk_map = {c["id"]: c for c in all_chunks}
    results: list[dict] = []
    for chunk_id in fused_ids[:top_k]:
        if chunk_id in chunk_map:
            results.append(chunk_map[chunk_id])

    return results
