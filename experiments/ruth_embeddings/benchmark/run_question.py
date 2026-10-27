"""Run one unchanged frozen benchmark question against both embedding backends."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

from gemma_2_embedding_model.models import ROOT

DIRECTORY = Path(__file__).resolve().parent


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def score_ranking(ranked_ids, gold_sets):
    if not gold_sets:
        return {"full_evidence_at_k": None, "first_relevant_rank": None}
    positives = set().union(*(set(group) for group in gold_sets))
    return {
        "full_evidence_at_k": {
            str(k): any(set(group) <= set(ranked_ids[:k]) for group in gold_sets)
            for k in (1, 2, 3)
        },
        "first_relevant_rank": next(
            (
                index
                for index, chunk_id in enumerate(ranked_ids, 1)
                if chunk_id in positives
            ),
            None,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question_id", nargs="?", default="RUTH-01")
    args = parser.parse_args()
    subprocess.run(
        [sys.executable, str(DIRECTORY / "validate.py")], check=True, cwd=ROOT
    )
    benchmark_file = DIRECTORY / "ruth_adversarial_v1.yaml"
    benchmark = yaml.safe_load(benchmark_file.read_text())
    case = next(
        (row for row in benchmark["questions"] if row["id"] == args.question_id), None
    )
    if case is None:
        parser.error(f"Unknown question ID: {args.question_id}")
    question = case["question"]
    corpus_directory = (ROOT / benchmark["scope"]["chunk_file"]).parent
    chunks = [
        json.loads(line)
        for line in (corpus_directory / "chunks.jsonl").read_text().splitlines()
    ]
    by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / "artifacts/evaluations/kjv/ruth" / case["id"] / run_id
    output.mkdir(parents=True)
    result = {
        "question_id": case["id"],
        "question": question,
        "benchmark_sha256": hashlib.sha256(benchmark_file.read_bytes()).hexdigest(),
        "corpus_directory": str(corpus_directory.relative_to(ROOT)),
        "corpus_size": len(chunks),
        "run_id": run_id,
        "status": "running",
        "query_kind": "query",
        "similarity": "cosine via dot product of unit vectors",
        "answer_generation_performed": False,
        "backends": {},
    }
    write_json(output / "results.json", result)
    print(f"{case['id']}: {question}", flush=True)
    for backend in ("qwen", "gemma"):
        documents_file = corpus_directory / backend / "embeddings.json"
        documents = json.loads(documents_file.read_text())
        print(f"Embedding the unchanged question with {backend}...", flush=True)
        started = time.perf_counter()
        with (output / f"{backend}-query.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "cli.py"),
                    "embed",
                    backend,
                    question,
                    "--kind",
                    "query",
                    "--output",
                    str(output / f"{backend}-query.json"),
                ],
                check=True,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        elapsed = time.perf_counter() - started
        query_payload = json.loads((output / f"{backend}-query.json").read_text())
        for key in ("model", "revision", "dimensions"):
            assert documents[key] == query_payload[key], f"Incompatible {backend} {key}"
        assert query_payload["kind"] == "query" and documents["kind"] == "document"
        assert (
            len(query_payload["data"]) == 1
            and query_payload["data"][0]["text"] == question
        )
        query = query_payload["data"][0]["embedding"]
        assert len(query) == documents["dimensions"] and all(
            math.isfinite(value) for value in query
        )
        assert abs(math.sqrt(sum(value * value for value in query)) - 1) < 1e-6
        assert {row["chunk_id"] for row in documents["data"]} == set(by_id)
        rankings = []
        for row in documents["data"]:
            chunk = by_id[row["chunk_id"]]
            assert row["text"] == chunk["text"]
            vector = row["embedding"]
            assert len(vector) == len(query) and all(
                math.isfinite(value) for value in vector
            )
            assert abs(math.sqrt(sum(value * value for value in vector)) - 1) < 1e-6
            rankings.append(
                {
                    "chunk_id": row["chunk_id"],
                    "reference": chunk["reference"],
                    "cosine": sum(a * b for a, b in zip(query, vector, strict=True)),
                    "text": row["text"],
                }
            )
        rankings.sort(key=lambda row: (-row["cosine"], row["chunk_id"]))
        for rank, row in enumerate(rankings, 1):
            row["rank"] = rank
        # Apply the frozen gold only after encoding and ranking all corpus chunks.
        metrics = score_ranking(
            [row["chunk_id"] for row in rankings],
            case["retrieval"]["sufficient_chunk_sets"],
        )
        result["backends"][backend] = {
            "model": documents["model"],
            "revision": documents["revision"],
            "document_embeddings_sha256": hashlib.sha256(
                documents_file.read_bytes()
            ).hexdigest(),
            "query_seconds_including_loading": round(elapsed, 3),
            "metrics": metrics,
            "rankings": rankings,
        }
        write_json(output / "results.json", result)
        print(f"{backend}: {metrics}", flush=True)
        for row in rankings[:3]:
            print(
                f"  {row['rank']}. {row['reference']} cosine={row['cosine']:.6f}",
                flush=True,
            )
    result["status"] = "complete"
    result["completed_at_utc"] = datetime.now(UTC).isoformat()
    write_json(output / "results.json", result)
    print(f"Saved: {output}", flush=True)


if __name__ == "__main__":
    main()
