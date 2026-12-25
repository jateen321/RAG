"""Chunk-size sweep: does chunk size change what retrieval finds?

Holds everything constant except chunk size: the same book slice, the same
30 questions, the production chunker (``indexer._chunk_text``) and the
production embedder (``indexer._embed_texts``, paced and retried). Overlap
scales with size, keeping production's ratios (100/800 floor, 250/800 ceiling),
so 800 reproduces the app's settings exactly and small sizes don't degenerate
into near-duplicate chunks (FINDINGS 6.2).

Search is in-memory cosine similarity: the app's Chroma store is never touched.

Quota (FINDINGS 68): the free tier counts every embedded text as one request,
100 per minute, and possibly ~1,000 per day per Google project. So:
  - each text's vector is cached on disk the moment its batch returns, so an
    interrupted run resumes instead of paying again;
  - batches are paced to stay under 90 texts per minute;
  - one run embeds at most --max-requests new texts (default 700), leaving
    headroom for the deployed app, which shares the project's daily quota;
  - sizes run cheapest first, and a size is scored only once fully embedded.
Size 200 was dropped: it alone was ~half the cost, and the dry run already
showed its main weakness (5 of 56 evidence snippets cut by hard splits).

Two comparisons, because a fixed top-k is unfair across sizes:
  fixed k   -- top 5 chunks, whatever their size (the app's default)
  budget    -- as many top chunks as fit ~4,000 characters of context

Scoring is evidence containment, not page match: a fact is "found" if one
retrieved chunk contains its evidence snippet; a story is "complete" only if
every one of its evidence snippets is in some retrieved chunk.

Usage:
    .venv/bin/python experiments/chunk_size/sweep.py <book.pdf> --dry-run
    .venv/bin/python experiments/chunk_size/sweep.py <book.pdf> [--max-requests 700]
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent))  # repo root, for `indexer`

import indexer  # noqa: E402
from book_text import load_slice, normalize  # noqa: E402

SIZES = [400, 800, 1200, 2000]
OVERLAP_FLOOR = 100 / 800      # production CHUNK_OVERLAP / CHUNK_SIZE
OVERLAP_CEILING = 250 / 800    # production MAX_CHUNK_OVERLAP / CHUNK_SIZE
FIXED_K = 5
CONTEXT_BUDGET = 4000          # characters of retrieved context
EMBED_BATCH = 45               # texts per call; each text is one quota request
BATCH_INTERVAL_S = 30          # 45 texts / 30 s = 90 per minute, under the 100 limit
CACHE = HERE / ".cache" / "vectors"


class BudgetSpent(Exception):
    """This run's --max-requests is used up; rerun later to resume."""


def make_chunks(text: str, size: int) -> list[str]:
    """Run the production chunker with size-scaled overlap limits."""
    indexer.CHUNK_SIZE = size
    indexer.CHUNK_OVERLAP = round(size * OVERLAP_FLOOR)
    indexer.MAX_CHUNK_OVERLAP = round(size * OVERLAP_CEILING)
    return [normalize(c["text"]) for c in indexer._chunk_text(text, page_num=0)]


def _cache_path(text: str) -> Path:
    key = hashlib.sha256(f"{indexer.EMBEDDING_MODEL}\n{text}".encode()).hexdigest()[:24]
    return CACHE / f"{key}.npy"


class Embedder:
    """Embeds texts at a quota-safe pace, caching each vector as soon as it arrives."""

    def __init__(self, max_requests: int):
        self.remaining = max_requests
        self.spent = 0
        self._last_call = 0.0
        CACHE.mkdir(parents=True, exist_ok=True)

    def missing(self, texts: list[str]) -> list[str]:
        return [t for t in dict.fromkeys(texts) if not _cache_path(t).exists()]

    def embed(self, texts: list[str]) -> np.ndarray:
        todo = self.missing(texts)
        for start in range(0, len(todo), EMBED_BATCH):
            batch = todo[start:start + EMBED_BATCH]
            if len(batch) > self.remaining:
                raise BudgetSpent
            wait = BATCH_INTERVAL_S - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            vectors = np.array(indexer._embed_batch(batch), dtype=np.float32)
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)  # cosine = dot
            for text, vector in zip(batch, vectors):
                np.save(_cache_path(text), vector)
            self.remaining -= len(batch)
            self.spent += len(batch)
            print(f"   embedded {self.spent} new texts this run", flush=True)
        return np.stack([np.load(_cache_path(t)) for t in texts])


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
    parser.add_argument("--max-requests", type=int, default=700,
                        help="most new texts to embed this run (default 700)")
    args = parser.parse_args()

    text, _ = load_slice(args.pdf)
    questions = json.load(open(HERE / "questions.json", encoding="utf-8"))
    total_snippets = sum(len(q["evidence"]) for q in questions)
    print(f"slice: {len(text):,} chars · {len(questions)} questions · {total_snippets} evidence snippets")

    embedder = Embedder(args.max_requests)
    plans = sorted(((size, make_chunks(text, size)) for size in SIZES), key=lambda p: len(p[1]))
    still_needed = sum(len(embedder.missing(c)) for _, c in plans)
    still_needed += len(embedder.missing([q["question"] for q in questions]))
    print(f"not yet embedded: {still_needed} texts · this run's budget: {args.max_requests}\n")

    q_vectors = None
    results, stopped = [], None
    for size, chunks in plans:  # cheapest first, so whole sizes finish early
        lengths = [len(c) for c in chunks]
        row = {
            "size": size,
            "overlap": f"{round(size * OVERLAP_FLOOR)}-{round(size * OVERLAP_CEILING)}",
            "chunks": len(chunks),
            "avg_len": round(sum(lengths) / len(lengths)),
            "embedded_chars": sum(lengths),
            "reachable": f"{reachable(questions, chunks)}/{total_snippets}",
        }
        if not args.dry_run and not stopped:
            try:
                if q_vectors is None:
                    q_vectors = embedder.embed([q["question"] for q in questions])
                sims = embedder.embed(chunks) @ q_vectors.T   # (chunks, questions)
            except BudgetSpent:
                stopped = "this run's --max-requests budget is used up"
            except RuntimeError as exc:  # indexer gave up: daily cap or persistent 429
                stopped = str(exc).splitlines()[0]
            else:
                ranked = np.argsort(-sims, axis=0).T          # per question, best first
                budget_k = max(1, math.ceil(CONTEXT_BUDGET / row["avg_len"]))
                row["fixed"] = score(questions, ranked, chunks, FIXED_K)
                row["budget"] = score(questions, ranked, chunks, budget_k)
        if not args.dry_run and "fixed" not in row:
            row["pending"] = len(embedder.missing(chunks))
        results.append(row)
        print(json.dumps(row), flush=True)

    if not args.dry_run:
        out = HERE / "results.json"
        json.dump(sorted(results, key=lambda r: r["size"]), open(out, "w"), indent=2)
        print(f"\nembedded {embedder.spent} new texts · wrote {out.relative_to(HERE.parent.parent)}")
        if stopped:
            print(f"STOPPED EARLY: {stopped}. Rerun the same command later to resume.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
