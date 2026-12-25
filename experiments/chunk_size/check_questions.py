"""Verify every evidence snippet exists in the book slice, and measure its spread.

For each question, prints where each evidence snippet sits (page and character
offset in the continuous text) and the "span": the distance from the first
snippet's start to the last snippet's end. A story question whose span is
larger than a chunk can only be answered by retrieving several chunks.

Usage:
    .venv/bin/python experiments/chunk_size/check_questions.py <book.pdf>
"""
import json
import sys
from pathlib import Path

from book_text import load_slice, normalize

HERE = Path(__file__).parent


def main(pdf_path: str) -> int:
    text, page_starts = load_slice(pdf_path)
    questions = json.load(open(HERE / "questions.json", encoding="utf-8"))
    missing = 0
    for q in questions:
        hits = []
        for snippet in q["evidence"]:
            needle = normalize(snippet)
            count = text.count(needle)
            pos = text.find(needle)
            if pos < 0:
                print(f"{q['id']}: MISSING  {snippet!r}")
                missing += 1
                continue
            page = max(p for p, start in page_starts if start <= pos)
            hits.append((pos, pos + len(needle), page, count))
        if not hits:
            continue
        span = max(end for _, end, _, _ in hits) - min(start for start, _, _, _ in hits)
        pages = sorted({page for _, _, page, _ in hits})
        dupes = [c for *_, c in hits if c > 1]
        note = f"  (snippet appears {max(dupes)}x)" if dupes else ""
        print(f"{q['id']} {q['type']:5}  pages={pages}  span={span:5d} chars{note}")
    print(f"\n{len(questions)} questions, {missing} missing snippets")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
