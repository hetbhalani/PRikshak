import os
import re
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors

load_dotenv()

MAX_BATCH_TEXTS = 32
MAX_BATCH_TOKENS = 12_000  # Stay safely under Gemini free-tier 30k TPM
MAX_CHUNK_CHARS = 24_000
_RETRY_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)


# Initialize the Gemini client once at module level.
def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured in .env")
    return genai.Client(api_key=api_key)


_client: genai.Client | None = None


# Return the shared Gemini client (lazy singleton).
def _ensure_client() -> genai.Client:
    global _client
    if _client is None:
        _client = _get_client()
    return _client


# Estimate token count conservatively for code chunks.
def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 3)


# Split texts into token-bounded batches so bursts stay under free-tier TPM limits.
def _make_batches(texts: list[str]) -> list[list[str]]:
    batches: list[list[str]] = []
    current: list[str] = []
    current_tokens = 0

    for raw in texts:
        text = raw[:MAX_CHUNK_CHARS]
        est = _estimate_tokens(text)
        if current and (len(current) >= MAX_BATCH_TEXTS or current_tokens + est > MAX_BATCH_TOKENS):
            batches.append(current)
            current = []
            current_tokens = 0
        current.append(text)
        current_tokens += est

    if current:
        batches.append(current)
    return batches


# Parse Gemini's suggested retry delay from a 429 error message.
def _parse_retry_delay(exc: Exception, default: float = 35.0) -> float:
    match = _RETRY_RE.search(str(exc))
    if match:
        return min(65.0, float(match.group(1)) + 2.0)
    return default


# Generate embeddings for a list of text chunks using Gemini's embedding model.
def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    if not texts:
        return []

    client = _ensure_client()
    all_embeddings: list[list[float]] = []

    for batch in _make_batches(texts):
        for attempt in range(4):
            try:
                result = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=batch,
                    config={
                        "task_type": task_type,
                        "output_dimensionality": 768,
                    },
                )
                break
            except genai_errors.ClientError as exc:
                if exc.code == 429 and attempt < 3:
                    wait_s = _parse_retry_delay(exc)
                    print(f"[embeddings] 429 TPM limit hit; retrying in {wait_s:.1f}s")
                    time.sleep(wait_s)
                    continue
                raise
            except genai_errors.ServerError as exc:
                if exc.code in {500, 502, 503, 504} and attempt < 3:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise
        for embedding in result.embeddings:
            all_embeddings.append(embedding.values)

    return all_embeddings


# Generate a single embedding for a search query.
def embed_query(query: str) -> list[float]:
    results = embed_texts([query], task_type="RETRIEVAL_QUERY")
    return results[0]
