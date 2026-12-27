import json
from pathlib import Path

from openagent_eval.metrics import MRR, HitRate

from app.indexing.chunker import chunk_files
from app.indexing.search import _bm25_search

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = Path(__file__).resolve().parent / "retrieval_dataset.json"
TOP_K = 5


# Chunk PRikshak's own app/ folder with the production chunker.
def _load_chunks() -> list[dict]:
    files = {
        path.relative_to(REPO_ROOT).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted((REPO_ROOT / "app").rglob("*.py"))
    }
    return [{**chunk, "id": i} for i, chunk in enumerate(chunk_files(files))]


# Score BM25 retrieval on the labeled questions (no database, network or LLM calls).
def run_retrieval_eval(top_k: int = TOP_K) -> dict[str, float]:
    chunks = _load_chunks()
    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    hit_rate, mrr = HitRate(), MRR()
    hits: list[float] = []
    ranks: list[float] = []

    for case in cases:
        expected = [
            c["content"]
            for c in chunks
            if c["path"] == case["path"] and c["symbol_name"] == case["symbol"]
        ]
        if not expected:
            raise ValueError(
                f"{case['symbol']} not found in {case['path']}: update {DATASET_PATH.name}"
            )
        retrieved = [
            chunks[chunk_id]["content"]
            for chunk_id, _score in _bm25_search(chunks, case["question"], top_k)
        ]
        scored = {"retrieved_contexts": retrieved, "ground_truth_contexts": expected}
        hits.append(hit_rate.evaluate(**scored).score)
        ranks.append(mrr.evaluate(**scored).score)

    return {"hit_rate": sum(hits) / len(hits), "mrr": sum(ranks) / len(ranks)}


if __name__ == "__main__":
    scores = run_retrieval_eval()
    print(f"BM25 hit rate@{TOP_K}: {scores['hit_rate']:.3f}")
    print(f"BM25 MRR@{TOP_K}: {scores['mrr']:.3f}")
