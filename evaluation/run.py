"""Run from the root with python -m evaluation.run [--qwen PATH] --output FILE."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from pypdf import PdfReader

from rag_core import RagService, retrieve
from rag_core.answers import MODE, UNKNOWN
from .legacy import chunks as legacy_chunks

ROOT = Path(__file__).resolve().parents[1]
LABELS = json.loads(Path(__file__).with_name("labels.json").read_text(encoding="utf8"))
FILES = sorted({row[0] for row in LABELS["facts"].values()})


def index_samples(rag, legacy):
    for name in FILES:
        path = ROOT / "samples" / name
        if legacy:
            pdf = PdfReader(str(path))
            pieces = [(i, s) for i, page in enumerate(pdf.pages, 1)
                      for s in legacy_chunks(page.extract_text() or "")]
            embeddings = rag.encoder.encode([s for _, s in pieces])
            rag.index.add(name, len(pdf.pages), pieces, embeddings)
        else:
            rag.ingest(name, path.read_bytes())
    return sum(doc["chunks"] for doc in rag.list_documents())


def evaluate(rag, question, expected):
    trace = {}

    def timed(*args):
        hits = retrieve(*args)
        trace.setdefault("rankings", []).append(hits)
        trace["ms"] = (perf_counter()-start)*1000
        return hits

    with patch("rag_core.retrieve", timed):
        start = perf_counter()
        response = rag.ask(question)
    elapsed = (perf_counter()-start)*1000
    merged = {}
    for i in range(4):
        for ranking in trace.get("rankings", []):
            if i < len(ranking):
                merged[ranking[i]["chunk_id"]] = ranking[i]
    hits = list(merged.values())
    answer, refs = response["answer"], response["sources"]
    found, ranks, relevant = set(), [], 0
    for rank, hit in enumerate(hits[:4], 1):
        ids = set()
        for key in expected:
            file, page, sentence, _ = LABELS["facts"][key]
            if ((file, page) == (hit["document"], hit["page"])
                    and sentence in " ".join(hit["body"].split())):
                ids.add(key)
        if ids:
            relevant += 1
            ranks.append(rank)
            found.update(ids)
    supported = set()
    correct_refs = 0
    for ref in refs:
        hit = next((h for h in hits if all(h[k] == v for k, v in ref.items())), None)
        if not hit:
            continue
        verified = set()
        for key in expected:
            file, page, sentence, value = LABELS["facts"][key]
            if (file, page) != (ref["document"], ref["page"]):
                continue
            if sentence in " ".join(hit["body"].split()) and any(
                    value in line and line.endswith(f"[{file}, p. {page}]") for line in answer.splitlines()):
                verified.add(key)
        correct_refs += int(bool(verified))
        supported.update(verified)
    correct = (all(LABELS["facts"][k][3] in answer for k in expected)
               and len(answer.splitlines()) == len(expected)) if expected else answer == UNKNOWN and not refs
    return dict(question=question, expected=expected, answer=answer, sources=refs, mode=MODE.get(),
                top4=[h["chunk_id"] for h in hits], latency_ms=round(trace.get("ms", 0), 2), total_ms=round(elapsed, 2),
                precision=relevant/4, recall=len(found)/len(expected) if expected else None,
                reciprocal_rank=1/ranks[0] if ranks else 0, correct=correct,
                correct_refs=correct_refs, all_cited=bool(expected) and supported == set(expected))


def summarize(rows):
    known = [r for r in rows if r["expected"]]
    unknown = [r for r in rows if not r["expected"]]
    citations = sum(len(r["sources"]) for r in rows)
    return dict(precision_at_4=mean(r["precision"] for r in known),
                recall_at_4=mean(r["recall"] for r in known),
                mrr_at_4=mean(r["reciprocal_rank"] for r in known),
                answer_correctness=mean(r["correct"] for r in known),
                citation_accuracy=sum(r["correct_refs"] for r in rows)/citations if citations else 0,
                citations=citations, full_support=mean(r["all_cited"] for r in known),
                unknown_accuracy=mean(r["correct"] for r in unknown),
                false_answers=sum(bool(r["sources"]) for r in unknown),
                fallback_count=sum("fallback" in r["mode"] for r in rows),
                mean_total_ms=mean(r["total_ms"] for r in rows),
                mean_ms=mean(r["latency_ms"] for r in rows),
                median_ms=median(r["latency_ms"] for r in rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--heldout", action="store_true")
    args = parser.parse_args()
    cases = LABELS["cases"]
    if args.heldout:
        cases = json.loads(Path(__file__).with_name("heldout.json").read_text(encoding="utf8"))
    if args.output.exists():
        parser.error("Choose a new report file.")
    results = {}
    with TemporaryDirectory() as tmp:
        shared = None
        for tag, size, overlap in [("words110", 110, 20), ("tokens128", 128, 20),
                                   ("tokens200", 200, 30), ("tokens240", 240, 40)]:
            rag = RagService(Path(tmp) / (tag + ".db"))
            rag.settings = replace(rag.settings, provider="local" if args.qwen else "offline",
                                   llm=str(args.qwen.resolve()) if args.qwen else "",
                                   top_k=4, min_score=0.28, retrieval="hybrid", query_mode="off",
                                   chunk_size=size, chunk_overlap=overlap)
            rag.index.profile = tag + ":" + str(overlap)
            if shared:
                rag.encoder, rag.reranker = shared
            shared = rag.encoder, rag.reranker
            count = index_samples(rag, tag == "words110")
            rag.encoder.encode(["warmup"])
            rag.reranker.rank("warmup", [{"body": "sample"}]*2)
            if rag.reranker.model is None:
                raise RuntimeError("The benchmark requires the local cross-encoder")
            rows = []
            for q, expected in cases:
                row = evaluate(rag, q, expected)
                rows.append(row)
                if not row["correct"]:
                    print("MISS", tag, q, ascii(row["answer"][:110]), flush=True)
            metrics = summarize(rows)
            print(tag, count, metrics, flush=True)
            results[tag] = dict(chunks=count, metrics=metrics, cases=rows)
            args.output.write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
