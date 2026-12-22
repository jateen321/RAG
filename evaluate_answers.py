"""Generate answers once, then score the saved file as often as needed.

    python evaluate_answers.py generate --limit 52   # calls Gemini, resumable
    python evaluate_answers.py score                 # reads the file, no API calls

``generate`` saves after every answer, so a quota error loses nothing: run the
same command again (after a pause, or with another key) and it skips what is
saved. It stores Gemini's untouched text and the passages it was shown, so
``score`` always tests the *current* citation code against the same answers.

Scores say whether citations point to real, expected passages. They do not say
whether a passage supports the claim it is cited for (faithfulness).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

from citation_sources import _matches, align_answer_sources, resolve_numbered_citations
from evaluate import (
    DEFAULT_DATASET,
    _rank_expected_source,
    _retrieve_result,
    load_dataset,
)

DEFAULT_ANSWERS = Path(__file__).parent / "evaluation" / "results_answers.json"
# One start every 4.6 s stayed under the key's per-minute limit (FINDINGS §87).
DEFAULT_PACE_S = 4.6
# One failure can be a malformed reply; two in a row is almost always the quota.
_MAX_CONSECUTIVE_FAILURES = 2
_PASSAGE_FIELDS = (
    "chunk_id", "source", "page", "timestamp", "source_type", "video_title", "text",
)
_MARKER = re.compile(r"⟦([^⟦⟧\n]+)⟧")


def load_answers(path: Path) -> dict[str, dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save_answers(path: Path, answers: dict[str, dict]) -> None:
    """Replace the file in one step, so an interrupted write cannot corrupt it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8",
    )
    temporary.replace(path)


def current_settings(top_k: int, retrieval_mode: str) -> dict:
    """What an answer depends on. Answers from different settings must not mix."""
    import rag_engine

    return {
        "model": rag_engine.LLM_MODEL,
        "prompt": hashlib.sha256(rag_engine.SYSTEM_PROMPT.encode()).hexdigest()[:12],
        "top_k": top_k,
        "retrieval_mode": retrieval_mode,
    }


def answer_question(question: str, top_k: int, retrieval_mode: str) -> dict:
    """Retrieve and answer one question, keeping what a later score needs."""
    import rag_engine

    retrieval = _retrieve_result(question, top_k, retrieval_mode)
    result = rag_engine.ask_with_sources(
        question, retrieval_result=retrieval, include_raw=True,
    )
    return {
        "question": question,
        "raw": result["raw_answer"],
        "insufficient": result["insufficient_information"],
        "passages": [
            {field: chunk.get(field) for field in _PASSAGE_FIELDS}
            for chunk in retrieval["chunks"]
        ],
    }


def generate(
    questions: list[dict], path: Path, settings: dict, pace_s: float = DEFAULT_PACE_S,
) -> bool:
    """Answer every question not saved yet. Returns True when all are saved."""
    answers = load_answers(path)
    if any(row.get("settings") != settings for row in answers.values()):
        raise ValueError(
            f"{path} holds answers made with a different model, prompt or retrieval "
            "setting. Pass a new --answers file so the two are not mixed."
        )

    def is_saved(item: dict) -> bool:
        # A reworded question needs a new answer.
        return answers.get(item["id"], {}).get("question") == item["question"]

    todo = [item for item in questions if not is_saved(item)]
    print(f"{len(questions) - len(todo)} already saved, {len(todo)} to generate")
    consecutive_failures = 0
    for index, item in enumerate(todo, 1):
        started = time.monotonic()
        try:
            row = answer_question(
                item["question"], settings["top_k"], settings["retrieval_mode"],
            )
        except Exception as exc:  # noqa: BLE001 - keep going; saved work is safe
            consecutive_failures += 1
            print(f"[{index}/{len(todo)}] {item['id']}: FAILED: {exc.__cause__ or exc}")
            if consecutive_failures >= _MAX_CONSECUTIVE_FAILURES:
                break
        else:
            consecutive_failures = 0
            answers[item["id"]] = {**row, "settings": settings}
            _save_answers(path, answers)
            print(f"[{index}/{len(todo)}] {item['id']}: saved")
        if index < len(todo):
            time.sleep(max(0.0, pace_s - (time.monotonic() - started)))

    missing = sum(not is_saved(item) for item in questions)
    print(f"\nSaved {len(questions) - missing} of {len(questions)}: {path}")
    if missing:
        print("Run the same command again to continue. For a per-minute limit wait a "
              "minute; for a daily limit change the Gemini key first.")
    return not missing


def _answer_language(text: str) -> str:
    """'hi' or 'en' by script, ignoring citations (source names mix scripts)."""
    body = _MARKER.sub("", text)
    devanagari = len(re.findall(r"[\u0900-\u097F]", body))
    return "hi" if devanagari > len(re.findall(r"[A-Za-z]", body)) else "en"


def score(questions: list[dict], answers: dict[str, dict]) -> dict:
    """Score saved answers with the current citation code. Makes no API calls."""
    counts: Counter = Counter()
    problems: dict[str, list[str]] = {}

    def problem(name: str, question_id: str) -> None:
        problems.setdefault(name, []).append(question_id)

    for item in questions:
        row = answers.get(item["id"])
        if row is None or row["question"] != item["question"]:
            counts["not_generated"] += 1
            continue
        counts["scored"] += 1
        passages = row["passages"]
        text, cited = resolve_numbered_citations(row["raw"], passages)
        shown = align_answer_sources(text, cited or passages, passages)

        markers = _MARKER.findall(text)
        valid = [m for m in markers if any(_matches(m, p) for p in passages)]
        counts["citations"] += len(markers)
        counts["valid_citations"] += len(valid)
        if len(valid) < len(markers):
            problem("citation matches no passage", item["id"])
        if any(passage not in shown for passage in cited):
            problem("cited passage missing from sources", item["id"])

        if item.get("language") in ("hi", "en"):
            counts["language_checked"] += 1
            if _answer_language(row["raw"]) == item["language"]:
                counts["same_language"] += 1
            else:
                problem("answered in the other language", item["id"])

        if item.get("category") == "unanswerable":
            counts["unanswerable"] += 1
            if row["insufficient"]:
                counts["unanswerable_declined"] += 1
            else:
                problem("answered an unanswerable question", item["id"])
            continue

        tier = item.get("difficulty", "n/a")
        counts[f"answerable_{tier}"] += 1
        retrieved = _rank_expected_source(item, passages) is not None
        if row["insufficient"]:
            problem("declined, right place retrieved" if retrieved
                    else "declined, right place not retrieved", item["id"])
        elif not valid:
            problem("answered with no valid citation", item["id"])
        if valid and _rank_expected_source(item, shown) is not None:
            counts[f"cites_expected_{tier}"] += 1
        elif valid:
            problem("cites only unexpected places", item["id"])

    return {"counts": dict(counts), "problems": problems}


def print_report(report: dict) -> None:
    counts = Counter(report["counts"])

    def line(label: str, part: int, whole: int) -> None:
        share = f"{part / whole:.3f}" if whole else "n/a"
        print(f"  {label:<44} {part:>4} / {whole:<4} {share}")

    print(f"Scored {counts['scored']} answers; {counts['not_generated']} not generated yet\n")
    line("citations that match a passage", counts["valid_citations"], counts["citations"])
    for tier in ("easy", "hard"):
        line(f"{tier}: cites an expected source or page",
             counts[f"cites_expected_{tier}"], counts[f"answerable_{tier}"])
    line("unanswerable: flagged insufficient",
         counts["unanswerable_declined"], counts["unanswerable"])
    line("answered in the question's language",
         counts["same_language"], counts["language_checked"])
    print("\nTo read:" if report["problems"] else "\nNo problems found.")
    for name, ids in report["problems"].items():
        print(f"  {name} ({len(ids)}): {', '.join(ids)}")
    print("\nNot measured: whether each cited passage supports its claim (faithfulness).")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("generate", help="Call Gemini and save each answer (resumable).")
    grade = commands.add_parser("score", help="Score saved answers. No API calls.")
    for command in (make, grade):
        command.add_argument("--limit", type=int, help="Only the first N questions.")
        command.add_argument("--answers", type=Path, default=DEFAULT_ANSWERS)
        command.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    make.add_argument("--top-k", type=int, default=5)
    make.add_argument("--retrieval-mode", default="direct",
                      choices=("direct", "hybrid", "pipeline", "adaptive"))
    make.add_argument("--pace", type=float, default=DEFAULT_PACE_S,
                      help="Seconds between question starts (default: %(default)s).")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    questions = load_dataset(args.dataset)[:args.limit]

    if args.command == "score":
        answers = load_answers(args.answers)
        if not answers:
            parser.error(f"no saved answers in {args.answers}; run generate first")
        print_report(score(questions, answers))
        return 0
    try:
        complete = generate(
            questions, args.answers,
            current_settings(args.top_k, args.retrieval_mode), args.pace,
        )
    except ValueError as exc:
        parser.error(str(exc))
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
