"""Generate answers once, then score the saved file as often as needed.

    python evaluate_answers.py generate --limit 52   # calls Gemini, resumable
    python evaluate_answers.py score                 # reads the file, no API calls
    python evaluate_answers.py judge --limit 52      # faithfulness; calls a second model

``generate`` saves after every answer, so a quota error loses nothing: run the
same command again (after a pause, or with another key) and it skips what is
saved. It stores Gemini's untouched text and the passages it was shown, so
``score`` always tests the *current* citation code against the same answers.

``score`` says whether citations point to real, expected passages. ``judge`` asks a
second model whether the passages support each claim (see faithfulness.py), and is
resumable in the same way. ``judge --controls`` tests the judge itself, on claims
whose right verdict is known.

The app chooses the search route for each question, as it does for real users.
``--retrieval-mode`` forces one route instead, to compare them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Callable

from citation_sources import _matches, align_answer_sources, resolve_numbered_citations
from evaluate import (
    DEFAULT_DATASET,
    _rank_expected_source,
    _retrieve_result,
    load_dataset,
)
from faithfulness import (
    JUDGE_MODEL,
    JUDGE_PROMPT,
    JUDGE_THINKING,
    check_claims,
    judge_answer,
)

DEFAULT_ANSWERS = Path(__file__).parent / "evaluation" / "results_answers.json"
CONTROLS = DEFAULT_ANSWERS.with_name("judge_controls.json")
# The free limit is 15 requests a minute. 4.6 s (13 a minute) still hit it now and
# then, because retries count too (FINDINGS §90).
DEFAULT_PACE_S = 5.0
# Rewriting, reranking and answering share that limit: three requests a question.
EXPANDED_PACE_S = 15.0
# The app's own route and passage count, unless a command asks for another.
DEFAULT_RETRIEVAL_MODE = "adaptive"
# Routes forced for a comparison keep the count used in earlier runs.
_FORCED_TOP_K = 5
# Replies can take far longer than the pace; waiting for several keeps up with it.
_WORKERS = 4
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


def generate_options(
    retrieval_mode: str, top_k: int | None, pace_s: float | None,
) -> tuple[int | None, float]:
    """Fill in the passage count and pace that suit the search route.

    A count of None lets the app decide, which only its own routes can do.
    """
    may_expand = retrieval_mode in ("adaptive", "pipeline")
    if top_k is None and not may_expand:
        top_k = _FORCED_TOP_K
    if pace_s is None:
        pace_s = EXPANDED_PACE_S if may_expand else DEFAULT_PACE_S
    return top_k, pace_s


def _route_settings(retrieval_mode: str) -> dict:
    """What decides the app's route and its passages; empty for forced simple routes."""
    if retrieval_mode not in ("adaptive", "pipeline"):
        return {}
    import config
    import retrieval_pipeline

    names = [
        "RERANK_MODEL", "TOP_K", "MIN_CONTEXT_CHUNKS", "MAX_CONTEXT_CHUNKS",
        "QUERY_RETRIEVAL_TOP_K", "QUERY_REWRITE_ENABLED", "QUERY_REWRITE_MAX_QUERIES",
        "RERANK_ENABLED", "RERANK_CANDIDATE_LIMIT",
    ]
    if retrieval_mode == "adaptive":
        names += [name for name in dir(config) if name.startswith("ADAPTIVE_")]
    prompts = retrieval_pipeline.QUERY_PLANNER_PROMPT + retrieval_pipeline.RERANK_PROMPT
    return {"route": {
        **{name: getattr(config, name) for name in names},
        "prompts": hashlib.sha256(prompts.encode()).hexdigest()[:12],
    }}


def current_settings(top_k: int | None, retrieval_mode: str) -> dict:
    """What an answer depends on. Answers from different settings must not mix."""
    import rag_engine

    # The answer schema, message template and language instructions shape answers
    # too, so the fingerprint covers all of them, with one sample question each.
    prompt = "\n".join([
        rag_engine.SYSTEM_PROMPT,
        json.dumps(rag_engine._ANSWER_SCHEMA, sort_keys=True),
        *(rag_engine._build_user_message([], sample)
          for sample in ("What is karma?", "कर्म क्या है?", "Karma kya hai?", "Karma")),
    ])
    return {
        "model": rag_engine.LLM_MODEL,
        "prompt": hashlib.sha256(prompt.encode()).hexdigest()[:12],
        "top_k": top_k,
        "retrieval_mode": retrieval_mode,
        **_route_settings(retrieval_mode),
    }


def answer_question(question: str, top_k: int | None, retrieval_mode: str) -> dict:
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
        "route": retrieval.get("route", retrieval_mode),
        "passages": [
            {field: chunk.get(field) for field in _PASSAGE_FIELDS}
            for chunk in retrieval["chunks"]
        ],
    }


def _run_resumable(
    items: list[dict],
    path: Path,
    settings: dict,
    is_saved: Callable[[dict, dict], bool],
    work: Callable[[dict], dict],
    pace_s: float,
    workers: int = _WORKERS,
) -> bool:
    """Do ``work`` for every item not saved yet, saving after each one.

    Starts are ``pace_s`` apart, for the per-minute limit; up to ``workers`` slow
    replies are awaited at once.

    ``is_saved(row, item)`` says whether a stored row still answers the item.
    Returns True when every item is saved.
    """
    rows = load_answers(path)
    if any(row.get("settings") != settings for row in rows.values()):
        raise ValueError(
            f"{path} holds results made with a different model, prompt or retrieval "
            "setting. Pass a new file so the two are not mixed."
        )

    def done(item: dict) -> bool:
        return item["id"] in rows and is_saved(rows[item["id"]], item)

    todo = [item for item in items if not done(item)]
    print(f"{len(items) - len(todo)} already saved, {len(todo)} to do")
    waiting, running = list(todo), {}
    next_start, finished, consecutive_failures = 0.0, 0, 0
    with ThreadPoolExecutor(workers) as pool:
        while running or waiting:
            now = time.monotonic()
            has_room = bool(waiting) and len(running) < workers
            if has_room and now >= next_start:
                item = waiting.pop(0)
                running[pool.submit(work, item)] = item
                next_start = now + pace_s
                continue
            until_next = max(0.0, next_start - now) if has_room else None
            if not running:
                time.sleep(until_next)
                continue
            completed, _ = wait(running, timeout=until_next, return_when=FIRST_COMPLETED)
            for future in completed:
                item = running.pop(future)
                finished += 1
                label = f"[{finished}/{len(todo)}] {item['id']}"
                try:
                    row = future.result()
                except Exception as exc:  # noqa: BLE001 - saved work is safe
                    print(f"{label}: FAILED: {exc.__cause__ or exc}", flush=True)
                    consecutive_failures += 1
                    if consecutive_failures >= _MAX_CONSECUTIVE_FAILURES:
                        waiting.clear()
                else:
                    consecutive_failures = 0
                    rows[item["id"]] = {**row, "settings": settings}
                    _save_answers(path, rows)
                    print(f"{label}: saved", flush=True)

    missing = sum(not done(item) for item in items)
    print(f"\nSaved {len(items) - missing} of {len(items)}: {path}")
    if missing:
        print("Run the same command again to continue. For a per-minute limit wait a "
              "minute; for a daily limit change the Gemini key first.")
    return not missing


def generate(
    questions: list[dict], path: Path, settings: dict, pace_s: float = DEFAULT_PACE_S,
) -> bool:
    """Answer every question not saved yet. Returns True when all are saved."""
    return _run_resumable(
        questions, path, settings,
        # A reworded question needs a new answer.
        is_saved=lambda row, item: row["question"] == item["question"],
        work=lambda item: answer_question(
            item["question"], settings["top_k"], settings["retrieval_mode"],
        ),
        pace_s=pace_s,
    )


def judge(
    items: list[dict], path: Path, model: str = JUDGE_MODEL,
    thinking: str | None = JUDGE_THINKING, pace_s: float = DEFAULT_PACE_S,
) -> bool:
    """Judge every ``{"id", "question", "raw", "passages"}`` item not saved yet."""
    settings = {
        "model": model, "prompt": hashlib.sha256(JUDGE_PROMPT.encode()).hexdigest()[:12],
        **({"thinking": thinking} if thinking else {}),
    }
    return _run_resumable(
        items, path, settings,
        # A regenerated answer needs a new judgement.
        is_saved=lambda row, item: row["raw"] == item["raw"],
        work=lambda item: {
            "raw": item["raw"],
            "claims": judge_answer(
                item["question"], item["raw"], item["passages"], model, thinking,
            ),
        },
        pace_s=pace_s,
    )


def judgement_path(
    answers: Path, model: str, thinking: str | None, controls: bool,
) -> Path:
    """One file per judge, so two judges can be compared but never mixed."""
    kind = "judge_controls" if controls else "judgements"
    return answers.with_name(f"{answers.stem}_{kind}_{model}{f'_{thinking}' if thinking else ''}.json")


def answers_to_judge(questions: list[dict], answers: dict[str, dict]) -> list[dict]:
    """Saved answers that make claims; a declined answer has none to check."""
    return [
        {"id": item["id"], **answers[item["id"]]}
        for item in questions
        if item["id"] in answers and not answers[item["id"]]["insufficient"]
    ]


def load_controls(answers: dict[str, dict]) -> list[dict]:
    """Known-verdict claims, each set against the passages of a saved answer."""
    controls = json.loads(CONTROLS.read_text(encoding="utf-8"))
    missing = {c["passages_from"] for c in controls} - set(answers)
    if missing:
        raise ValueError(f"generate these answers first: {', '.join(sorted(missing))}")
    return [
        {
            **control,
            "question": answers[control["passages_from"]]["question"],
            "raw": control["answer"],
            "passages": answers[control["passages_from"]]["passages"],
        }
        for control in controls
    ]


def _judged(items: list[dict], judgements: dict[str, dict]) -> list[tuple[dict, list[dict]]]:
    return [
        (item, check_claims(judgements[item["id"]]["claims"], item["passages"]))
        for item in items
        if judgements.get(item["id"], {}).get("raw") == item["raw"]
    ]


def print_control_report(items: list[dict], judgements: dict[str, dict]) -> None:
    right = 0
    judged = _judged(items, judgements)
    for item, claims in judged:
        # A control may be split in two; it is faithful only if every part is.
        got = tuple(
            bool(claims) and all(c[k] for c in claims) for k in ("faithful", "citation_ok")
        )
        expected = (item["faithful"], item["citation_ok"])
        right += got == expected
        print(f"  {'ok   ' if got == expected else 'WRONG'} {item['id']:<22} "
              f"faithful={got[0]} citation_ok={got[1]}  ({item['why']})")
        if got != expected:
            for claim in claims:
                print(f"        {claim['verdict']}: {claim['claim']} | {claim['reason']}")
    print(f"\nJudge agreed with {right} of {len(judged)} known verdicts")


def print_faithfulness_report(items: list[dict], judgements: dict[str, dict]) -> None:
    judged = _judged(items, judgements)
    claims = [claim for _, group in judged for claim in group]
    cited = [claim for claim in claims if claim["cited"]]
    faithful = sum(claim["faithful"] for claim in claims)

    def line(label: str, part: int, whole: int) -> None:
        print(f"  {label:<44} {part:>4} / {whole:<4} {f'{part / whole:.3f}' if whole else 'n/a'}")

    print(f"Judged {len(judged)} of {len(items)} answers that make claims\n")
    line("faithfulness: claims fully supported", faithful, len(claims))
    line("cited claims supported by a cited passage",
         sum(claim["citation_ok"] for claim in cited), len(cited))
    line("answers with every claim supported",
         sum(all(c["faithful"] for c in group) for _, group in judged), len(judged))
    line("judge quotes really found in the passage",
         sum(c["quote_found"] is True for c in claims),
         sum(c["quote_found"] is not None for c in claims))
    print("\nTo read (the judge can be wrong):")
    for item, group in judged:
        for claim in group:
            notes = [
                text for text, applies in (
                    (claim["verdict"], not claim["faithful"]),
                    ("no citation", not claim["cited"]),
                    ("supported, but not by its citation",
                     claim["faithful"] and claim["cited"] and not claim["citation_ok"]),
                    ("judge's quote not found", claim["quote_found"] is False),
                ) if applies
            ]
            if notes:
                print(f"  {item['id']} [{'; '.join(notes)}] cites {claim['cited']}\n"
                      f"      {claim['claim']}\n      {claim['reason']}")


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
        # Older files did not save the route each answer took.
        counts[f"route_{row.get('route', 'not recorded')}"] += 1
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

    print(f"Scored {counts['scored']} answers; {counts['not_generated']} not generated yet")
    routes = {name[6:]: n for name, n in counts.items() if name.startswith("route_")}
    print("Search route: " + (", ".join(f"{k} {n}" for k, n in sorted(routes.items())) or "n/a"))
    print()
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
    print("\nWhether a cited passage supports its claim is a separate check: judge.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("generate", help="Call Gemini and save each answer (resumable).")
    grade = commands.add_parser("score", help="Score saved answers. No API calls.")
    check = commands.add_parser("judge", help="Check claims against passages (resumable).")
    for command in (make, grade, check):
        command.add_argument("--limit", type=int, help="Only the first N questions.")
        command.add_argument("--answers", type=Path, default=DEFAULT_ANSWERS)
        command.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    make.add_argument("--top-k", type=int,
                      help="Passages per question (default: the app's own choice).")
    make.add_argument("--retrieval-mode", default=DEFAULT_RETRIEVAL_MODE,
                      choices=("direct", "hybrid", "pipeline", "adaptive"),
                      help="adaptive lets the app choose, as for real users; the others "
                           "force one route (default: %(default)s).")
    check.add_argument("--judge-model", default=JUDGE_MODEL)
    check.add_argument("--thinking", choices=("low", "medium", "high"), default=JUDGE_THINKING,
                       help="How long the judge thinks (default: %(default)s).")
    check.add_argument("--controls", action="store_true",
                       help="Test the judge on claims with known verdicts instead.")
    make.add_argument("--pace", type=float,
                      help=f"Seconds between starts (default: {EXPANDED_PACE_S:g} when the "
                           f"app may rewrite and rerank, else {DEFAULT_PACE_S:g}).")
    check.add_argument("--pace", type=float, default=DEFAULT_PACE_S,
                       help="Seconds between starts (default: %(default)s).")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    questions = load_dataset(args.dataset)[:args.limit]

    if args.command != "generate":
        answers = load_answers(args.answers)
        if not answers:
            parser.error(f"no saved answers in {args.answers}; run generate first")
    if args.command == "score":
        print_report(score(questions, answers))
        return 0
    try:
        if args.command == "judge":
            path = judgement_path(
                args.answers, args.judge_model, args.thinking, args.controls,
            )
            if args.controls:
                items, report = load_controls(answers), print_control_report
            else:
                items, report = answers_to_judge(questions, answers), print_faithfulness_report
            complete = judge(items, path, args.judge_model, args.thinking, args.pace)
            print()
            report(items, load_answers(path))
            return 0 if complete else 1
        top_k, pace = generate_options(args.retrieval_mode, args.top_k, args.pace)
        complete = generate(
            questions, args.answers, current_settings(top_k, args.retrieval_mode), pace,
        )
    except ValueError as exc:
        parser.error(str(exc))
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
