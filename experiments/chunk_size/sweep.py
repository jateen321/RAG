"""Chunk-size sweep: does chunk size change what retrieval finds?

Holds everything constant except chunk size: the same book slice, the same
30 questions, the production chunker (``indexer._chunk_text``) and the
production embedder (``indexer._embed_texts``, paced and retried). Overlap
scales with size, keeping production's ratios (100/800 floor, 250/800 ceiling),
so 800 reproduces the app's settings exactly and small sizes don't degenerate
into near-duplicate chunks (FINDINGS 6.2).

Search is in-memory cosine similarity: the app's Chroma store is never touched.
Embeddings are cached on disk, so a rerun costs no quota.

Two comparisons, because a fixed top-k is unfair across sizes:
  fixed k   -- top 5 chunks, whatever their size (the app's default)
  budget    -- as many top chunks as fit ~4,000 characters of context

Scoring is evidence containment, not page match: a fact is "found" if one
retrieved chunk contains its evidence snippet; a story is "complete" only if
every one of its evidence snippets is in some retrieved chunk.

Usage:
    .venv/bin/python experiments/chunk_size/sweep.py <book.pdf> --dry-run
    .venv/bin/python experiments/chunk_size/sweep.py <book.pdf>
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent))  # repo root, for `indexer`

import indexer  # noqa: E402
from book_text import load_slice, normalize  # noqa: E402

SIZES = [200, 400, 800, 1200, 2000]
OVERLAP_FLOOR = 100 / 800      # production CHUNK_OVERLAP / CHUNK_SIZE
OVERLAP_CEILING = 250 / 800    # production MAX_CHUNK_OVERLAP / CHUNK_SIZE
FIXED_K = 5
CONTEXT_BUDGET = 4000          # characters of retrieved context
EMBED_BATCH = 50
CACHE = HERE / ".cache"


def make_chunks(text: str, size: int) -> list[str]:
    """Run the production chunker with size-scaled overlap limits."""
    indexer.CHUNK_SIZE = size
    indexer.CHUNK_OVERLAP = round(size * OVERLAP_FLOOR)
    indexer.MAX_CHUNK_OVERLAP = round(size * OVERLAP_CEILING)
    return [normalize(c["text"]) for c in indexer._chunk_text(text, page_num=0)]


def embed(texts: list[str], name: str) -> np.ndarray:
    """Embed texts, reusing the on-disk cache when the texts are unchanged."""
    CACHE.mkdir(exist_ok=True)
    key = hashlib.sha256("\n".join([indexer.EMBEDDING_MODEL, *texts]).encode()).hexdigest()[:16]
    path = CACHE / f"{name}_{key}.npy"
    if path.exists():
        return np.load(path)
    vectors = np.array(indexer._embed_texts(texts, batch_size=EMBED_BATCH), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)  # cosine = dot product
    np.save(path, vectors)
    return vectors


def found(snippet: str, chunks: list[str]) -> bool:
    needle = normalize(snippet)
    return any(needle in chunk for chunk in chunks)


def score(questions, ranked, chunks, k) -> dict:
    """Score one cutoff k. ``ranked[i]`` is question i's chunk ids, best first."""
    facts = [i for i, q in enumerate(questions) if q["type"] == "fact"]
    stories = [i for i, q in enumerate(questions) if q["type"] == "story"]

    def top(i):
        return [chunks[c] for c in ranked[i][:k]]

    fact_hit = sum(found(questions[i]["evidence"][0], top(i)) for i in facts) / len(facts)
    piece_recall, complete = [], 0
    for i in stories:
        hits = [found(s, top(i)) for s in questions[i]["evidence"]]
        piece_recall.append(sum(hits) / len(hits))
        complete += all(hits)
    return {
        "k": k,
        "fact_hit": round(fact_hit, 3),
        "story_complete": round(complete / len(stories), 3),
        "story_piece_recall": round(sum(piece_recall) / len(stories), 3),
    }


def reachable(questions, chunks) -> int:
    """Evidence snippets that exist intact in at least one chunk (the ceiling)."""
    return sum(found(s, chunks) for q in questions for s in q["evidence"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdf")
    parser.add_argument("--dry-run", action="store_true", help="chunk only; no API calls")
    args = parser.parse_args()

    text, _ = load_slice(args.pdf)
    questions = json.load(open(HERE / "questions.json", encoding="utf-8"))
    total_snippets = sum(len(q["evidence"]) for q in questions)
    print(f"slice: {len(text):,} chars · {len(questions)} questions · {total_snippets} evidence snippets\n")

    q_vectors = None if args.dry_run else embed([q["question"] for q in questions], "questions")
    results = []
    for size in SIZES:
        chunks = make_chunks(text, size)
        lengths = [len(c) for c in chunks]
        row = {
            "size": size,
            "overlap": f"{round(size * OVERLAP_FLOOR)}-{round(size * OVERLAP_CEILING)}",
            "chunks": len(chunks),
            "avg_len": round(sum(lengths) / len(lengths)),
            "embedded_chars": sum(lengths),
            "reachable": f"{reachable(questions, chunks)}/{total_snippets}",
        }
        if not args.dry_run:
            sims = embed(chunks, f"chunks{size}") @ q_vectors.T   # (chunks, questions)
            ranked = np.argsort(-sims, axis=0).T                  # per question, best first
            budget_k = max(1, math.ceil(CONTEXT_BUDGET / row["avg_len"]))
            row["fixed"] = score(questions, ranked, chunks, FIXED_K)
            row["budget"] = score(questions, ranked, chunks, budget_k)
        results.append(row)
        print(json.dumps(row))

    if not args.dry_run:
        out = HERE / "results.json"
        json.dump(results, open(out, "w"), indent=2)
        print(f"\nwrote {out.relative_to(HERE.parent.parent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
