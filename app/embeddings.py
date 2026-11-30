import os

from dotenv import load_dotenv
from google import genai

load_dotenv()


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


# Generate embeddings for a list of text chunks using Gemini's embedding model.
def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    if not texts:
        return []

    client = _ensure_client()

    # Gemini embedding API has a batch limit of 100 texts per call.
    batch_size = 100
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        result = client.models.embed_content(
            model="gemini-embedding-001",
            contents=batch,
            config={
                "task_type": task_type,
                "output_dimensionality": 768,
            },
        )
        for embedding in result.embeddings:
            all_embeddings.append(embedding.values)

    return all_embeddings


# Generate a single embedding for a search query.
def embed_query(query: str) -> list[float]:
    results = embed_texts([query], task_type="RETRIEVAL_QUERY")
    return results[0]
