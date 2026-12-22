"""Compare exact same uncached questions across local Qwen planning modes."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from rag_core import RagService, understanding
from rag_core.answers import MODE, UNKNOWN
from rag_core.local_qwen import warm_model
from .run import LABELS, index_samples

CASES = [
    ("tell me all functional reuqrements", ["functional"]),
    ("List the non-functional requirements.", ["nonfunctional"]),
    ("What is the hotel reimbursement limit?", ["hotel"]),
    ("How much can I spend per night on accommodation?", ["hotel"]),
    ("What is the maximum nightly hotel allowance?", ["hotel"]),
    ("How long can I borrow a laptop?", ["laptop"]),
    ("How soon after my trip do I have to file for reimbursement?", ["deadline"]),
    ("What is the hotel limit and when must I submit travel expense claims?", ["hotel", "deadline"]),
    ("What is the hotel cancellation fee?", []),
    ("What is the archive scanning discount?", []),
    ("What is the BCP review period?", ["period"]),
    ("How much does an archive carton cost?", []),
]
BRIEF = ("Functional requirements\n- Upload files.\n- Delete files.\n"
         "Non-functional requirements\n- Keep backups.\n"
         "3. Definitions\nBusiness Continuity Plan (BCP) is the recovery policy.\n"
         "The Business Continuity Plan review period is 90 days.")
FACTS = {**LABELS["facts"],
         "functional": ["brief.txt", 1, "Upload files.", "Delete files."],
         "nonfunctional": ["brief.txt", 1, "Keep backups.", "Keep backups."],
         "period": ["brief.txt", 1, "The Business Continuity Plan review period is 90 days.", "90 days"]}


def measure(rag, question, expected):
    calls = []
    actual = understanding.rewrite

    def timed(*args):
        t = perf_counter()
        try:
            return actual(*args)
        finally:
            calls.append(round((perf_counter()-t)*1000, 2))

    with patch.object(understanding, "rewrite", timed):
        t = perf_counter()
        reply = rag.ask(question)
        elapsed = (perf_counter()-t)*1000
    text, refs = reply["answer"], reply["sources"]
    pairs = {(r["document"], r["page"]) for r in refs}
    okay = (pairs == {(FACTS[k][0], FACTS[k][1]) for k in expected}
            and all(FACTS[k][2] in text and FACTS[k][3] in text for k in expected))
    if not expected:
        okay = not refs and text == UNKNOWN
    if "functional" in expected:
        okay &= "Keep backups" not in text
    if "nonfunctional" in expected:
        okay &= "Upload files" not in text
    for ref in refs:
        chunks = rag.list_chunks(ref["document_id"])
        row = next(c for c in chunks if c["chunk_id"] == ref["chunk_id"])
        okay &= row["filename"] == ref["document"] and row["page"] == ref["page"]
        okay &= any(FACTS[k][2] in " ".join(row["text"].split()) for k in expected)
    return dict(question=question, expected=expected, answer=text, correct=okay, mode=MODE.get(),
                plan=understanding.TRACE.get(), planning_ms=calls, total_ms=round(elapsed, 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new report path.")
    results = {}
    with TemporaryDirectory() as tmp:
        rag = RagService(Path(tmp)/"queries.db")
        rag.settings = replace(rag.settings, provider="local", llm=str(args.qwen.resolve()),
                               local_model="", top_k=4, min_score=0.28, retrieval="hybrid")
        index_samples(rag, False)
        rag.ingest("brief.txt", BRIEF.encode())
        warm_model(rag.settings.llm)
        if rag.reranker.scores("warmup", [{"body": "sample"}]) is None:
            raise RuntimeError("The benchmark requires the local reranker.")
        for mode in ("off", "weak", "always"):
            rag.cache.clear()
            rag.settings = replace(rag.settings, query_mode=mode)
            rows = []
            for q, facts in CASES:
                row = measure(rag, q, facts)
                print(mode, q, row["correct"], row["plan"], row["total_ms"], flush=True)
                rows.append(row)
            latencies = [r["total_ms"] for r in rows]
            results[mode] = dict(correct=sum(r["correct"] for r in rows), n=len(rows),
                                 calls=sum(len(r["planning_ms"]) for r in rows),
                                 mean_ms=round(mean(latencies), 2), median_ms=round(median(latencies), 2),
                                 cases=rows)
            args.output.write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
