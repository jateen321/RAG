"""Audit the evaluation dataset against what is actually indexed.

Two checks, because a question set can be wrong in two different ways:

1. Answerable questions must have their `evidence` snippet present in a chunk
   at the stated source (and page, when match == "page"). This is what stops
   ground truth being written from memory of a book rather than from the OCR'd
   text the retriever will actually see.
2. Unanswerable questions must have NO lexical support in the corpus. If a
   distinctive term turns up, the question is quietly answerable and it is
   measuring the opposite of what it claims to.
"""

import json
import re
import sys
from pathlib import Path

import chromadb

# Run from anywhere: the repo root holds config.py, this file lives one level down.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

_norm = lambda s: re.sub(r"\s+", " ", s).strip()

# Distinctive terms per unanswerable question. If any appears, the premise fails.
ABSENCE_TERMS = {
    "unans-01-en": ["Reliance Industries", "market capitalisation", "market capitalization"],
    "unans-02-hi": ["इलेक्ट्रिक वाहन", "इलेक्ट्रॉनिक वाहन"],
    "unans-03-en": ["T20 World Cup", "ICC Men's"],
    "unans-04-hi": ["पायथन", "मशीन लर्निंग"],
    "unans-05-en": ["WiFi password", "wifi password"],
    "unans-06-hi": ["क्रिप्टोकरेंसी", "बिटकॉइन"],
    # Batch 2. Terms picked by scanning the corpus first, not guessed. Note a
    # naive substring scan gives false positives on short tokens ("gst" matched
    # 340 times inside other words), so these are all >= 6 characters.
    "unans-07-hi": ["नाथूराम", "गोडसे"],
    "unans-08-en": ["penicillin", "पेनिसिलिन"],
    "unans-09-hi": ["क्वांटम", "quantum"],
    "unans-10-en": ["vaccine", "टीकाकरण"],
    # The answer (the maker), not the topic: since 2026-12-17 "Why the Internet
    # is Dying" names चैटजीपीटी twice but never its maker. "open ai" is not a
    # usable term: it matches "open air" in essence-of-hinduism.pdf.
    "unans-11-hi": ["openai", "ओपनएआई", "ओपन एआई"],
    "unans-12-en": ["insulin", "इंसुलिन"],
    "unans-13-hi": ["ब्लॉकचेन", "blockchain"],
    "unans-14-en": ["मौसम पूर्वानुमान", "imd forecast"],
    # Batch 3 (2026-12-17): deliberately adjacent to indexed books, to test
    # that topic overlap alone does not make a question answerable.
    "unans-15-en": ["Hindu Succession", "Succession Act", "उत्तराधिकार अधिनियम"],
    "unans-16-hi": ["क्लिनिकल ट्रायल", "clinical trial"],
    "unans-17-en": ["Article 370", "अनुच्छेद 370", "abrogation"],
    # Batch 4. "calorie"/"कैलोरी" alone are NOT absent (8 chunks, one a
    # food-labelling passage naming skim milk), so the terms are milk-specific.
    "unans-18-en": ["toll tax", "toll plaza", "टोल टैक्स", "टोल प्लाजा"],
    "unans-19-hi": ["net profit", "शुद्ध लाभ"],
    "unans-20-en": ["calories in milk", "दूध में कैलोरी", "glass of milk"],
    "unans-21-hi": ["carbon dating", "कार्बन डेटिंग", "radiocarbon"],
    # Batch 5. "AI"/"एआई" alone are NOT absent (33 chunks), and "योजना" would
    # hit the Upanishad publisher (Yug Nirman Yojana), so terms are specific.
    "unans-22-hi": ["IndiaAI", "AI mission", "एआई मिशन", "reskilling", "रीस्किलिंग"],
    "unans-23-en": ["export revenue", "एक्सपोर्ट रेवेन्यू", "निर्यात आय"],
}


def main(path: str) -> int:
    col = chromadb.PersistentClient(path=config.CHROMA_DB_PATH).get_collection(
        config.COLLECTION_NAME
    )
    got = col.get(include=["documents", "metadatas"])
    docs, metas = got["documents"], got["metadatas"]
    corpus = " ".join(_norm(d) for d in docs)

    data = json.load(open(path, encoding="utf-8"))
    ok = fail = 0

    for q in data:
        if q["category"] == "unanswerable":
            leaks = [t for t in ABSENCE_TERMS.get(q["id"], []) if t.lower() in corpus.lower()]
            if leaks:
                fail += 1
                print(f"[FAIL] {q['id']}: premise broken — corpus contains {leaks}")
            else:
                ok += 1
                print(f"[ OK ] {q['id']}: absent from corpus (checked {len(ABSENCE_TERMS.get(q['id'],[]))} terms)")
            continue

        hits = []
        for doc, md in zip(docs, metas):
            if md.get("source_name") not in q["expected_sources"]:
                continue
            # Same rule as evaluate.expected_pages_for (kept inline: importing
            # evaluate would load the retriever and its API client).
            pages = (q.get("expected_pages_by_source") or {}).get(
                md.get("source_name"), q["expected_pages"]
            )
            if q["match"] == "page" and md.get("page_number") not in pages:
                continue
            hits.append(_norm(doc))

        # Every sentence of a multi-passage evidence_set must be present, and
        # inside ONE chunk: evaluate's evidence_recall matches chunk by chunk,
        # so a sentence split across a chunk boundary would always score 0.
        evidence = q.get("evidence_set") or [q["evidence"]]
        missing = [e for e in evidence if not any(_norm(e) in h for h in hits)]
        if not missing:
            ok += 1
            print(f"[ OK ] {q['id']}: evidence found ({len(evidence)} sentence(s), "
                  f"{len(hits)} chunk(s), match={q['match']})")
        else:
            fail += 1
            print(f"[FAIL] {q['id']}: {len(missing)} of {len(evidence)} evidence sentence(s) "
                  f"not inside any one chunk ({len(hits)} candidate chunk(s)): {missing[0][:60]}")

    print(f"\nverified {ok} ok, {fail} failed, of {len(data)}")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "evaluation/questions_v2.json"))
