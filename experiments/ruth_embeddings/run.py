"""Embed Ruth through both existing CLI backends using the same verse chunks."""

import hashlib
import json
import math
import re
import subprocess
import sys
import time
from datetime import UTC, datetime

from gemma_2_embedding_model.models import GEMMA_PATH, QWEN_PATH, ROOT

SOURCE = ROOT / "artifacts/resources/kjv-markdown-master/08 - Ruth - KJV.md"
MAX_CHARACTERS = 2400
MAX_TOKENS = 1024


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, allow_nan=False) + "\n")


def prepare_chunks():
    chapters = {}
    chapter = None
    for line in SOURCE.read_text(encoding="utf-8").splitlines():
        if match := re.fullmatch(r"## Ruth Chapter (\d+)", line):
            chapter = int(match[1])
            chapters[chapter] = []
        elif match := re.fullmatch(r"(\d+) (.+)", line):
            if chapter is None:
                raise ValueError("Verse before chapter heading")
            chapters[chapter].append((int(match[1]), line))
        elif line.strip() and line not in ("# Ruth", "## eof"):
            raise ValueError(f"Unexpected source line: {line}")

    chunks = []

    def append_chunk(chapter, verses):
        first, last = verses[0][0], verses[-1][0]
        reference = f"Ruth {chapter}:{first}-{last}"
        text = reference + "\n\n" + "\n\n".join(line for _, line in verses)
        chunks.append(
            {
                "chunk_id": f"kjv-ruth-{chapter:02d}-{first:02d}-{last:02d}",
                "reference": reference,
                "chapter": chapter,
                "verse_start": first,
                "verse_end": last,
                "verse_count": len(verses),
                "text": text,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
        )

    for chapter, verses in chapters.items():
        assert [number for number, _ in verses] == list(range(1, len(verses) + 1))
        pending = []
        for verse in verses:
            if (
                pending
                and sum(len(line) + 2 for _, line in pending + [verse]) > MAX_CHARACTERS
            ):
                append_chunk(chapter, pending)
                pending = []
            pending.append(verse)
        if pending:
            append_chunk(chapter, pending)
    source_coverage = [
        (chapter, number)
        for chapter, verses in chapters.items()
        for number, _ in verses
    ]
    chunk_coverage = [
        (row["chapter"], number)
        for row in chunks
        for number in range(row["verse_start"], row["verse_end"] + 1)
    ]
    assert chunk_coverage == source_coverage, (
        "Every verse must appear exactly once, in order"
    )
    assert list(chapters) == [1, 2, 3, 4]
    return chunks, len(source_coverage)


def preflight(chunks):
    from transformers import AutoTokenizer

    gemma_tokenizer = AutoTokenizer.from_pretrained(
        str(GEMMA_PATH), local_files_only=True
    )
    binary = ROOT / "runtime/llama.cpp/build/bin/llama-tokenize"
    for row in chunks:
        completed = subprocess.run(
            [
                str(binary),
                "--model",
                str(QWEN_PATH),
                "--stdin",
                "--ids",
                "--no-escape",
                "--log-verbosity",
                "0",
            ],
            input=row["text"],
            capture_output=True,
            text=True,
            check=True,
            cwd=ROOT,
        )
        # llama-tokenize uses the GGUF's add-BOS setting; reserve two tokens
        # for BOS/EOS differences from llama-embedding's add-special mode.
        row["qwen_token_upper_bound"] = len(json.loads(completed.stdout)) + 2
        row["gemma_document_tokens"] = len(
            gemma_tokenizer("title: none | text: " + row["text"])["input_ids"]
        )
        assert (
            max(row["qwen_token_upper_bound"], row["gemma_document_tokens"])
            <= MAX_TOKENS
        ), row["reference"]


def main():
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / "artifacts/embeddings/kjv/ruth" / run_id
    output.mkdir(parents=True)
    chunks, verse_count = prepare_chunks()
    print(f"Preparing Ruth: {verse_count} verses, {len(chunks)} chunks", flush=True)
    preflight(chunks)
    write_jsonl(output / "chunks.jsonl", chunks)
    manifest = {
        "run_id": run_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "status": "prepared",
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "book": "Ruth",
        "translation": "KJV",
        "chapters": 4,
        "verses": verse_count,
        "chunks": len(chunks),
        "chunking": {
            "whole_verses": True,
            "chapter_boundaries": True,
            "overlap": 0,
            "target_max_characters": MAX_CHARACTERS,
        },
        "max_tokens": MAX_TOKENS,
        "batch_size": 1,
        "kind": "document",
        "chunk_file": "chunks.jsonl",
        "backends": {},
    }
    write_json(output / "manifest.json", manifest)
    summary = {}
    for backend, dimensions in (("qwen", 4096), ("gemma", 768)):
        directory = output / backend
        directory.mkdir()
        print(f"Embedding {len(chunks)} chunks with {backend}...", flush=True)
        started = time.perf_counter()
        with (directory / "run.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "cli.py"),
                    "embed",
                    backend,
                    *[row["text"] for row in chunks],
                    "--kind",
                    "document",
                    "--max-tokens",
                    str(MAX_TOKENS),
                    "--output",
                    str(directory / "embeddings.json"),
                ],
                check=True,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        elapsed = time.perf_counter() - started
        payload = json.loads((directory / "embeddings.json").read_text())
        assert len(payload["data"]) == len(chunks)
        for chunk, row in zip(chunks, payload["data"], strict=True):
            assert row["text"] == chunk["text"]
            row["chunk_id"] = chunk["chunk_id"]
            row["reference"] = chunk["reference"]
        vectors = [row["embedding"] for row in payload["data"]]
        norms = [
            math.sqrt(sum(value * value for value in vector)) for vector in vectors
        ]
        assert all(
            len(vector) == dimensions and all(math.isfinite(value) for value in vector)
            for vector in vectors
        )
        assert all(abs(norm - 1) < 1e-6 for norm in norms)
        assert len({tuple(vector) for vector in vectors}) == len(vectors)
        write_json(directory / "embeddings.json", payload)
        summary[backend] = {
            "vectors": len(vectors),
            "dimensions": dimensions,
            "norm_min": min(norms),
            "norm_max": max(norms),
            "elapsed_seconds_including_loading": round(elapsed, 3),
            "nearest_other_chunk": [
                {
                    "chunk_id": chunks[index]["chunk_id"],
                    "nearest_chunk_id": chunks[nearest]["chunk_id"],
                    "cosine": score,
                }
                for index, vector in enumerate(vectors)
                for score, nearest in [
                    max(
                        (
                            sum(a * b for a, b in zip(vector, other, strict=True)),
                            other_index,
                        )
                        for other_index, other in enumerate(vectors)
                        if other_index != index
                    )
                ]
            ],
        }
        manifest["backends"][backend] = {
            "model": payload["model"],
            "revision": payload["revision"],
            "dimensions": dimensions,
            "file": f"{backend}/embeddings.json",
            "pooling": "last" if backend == "qwen" else "mean",
            "weights": QWEN_PATH.name
            if backend == "qwen"
            else "text-only BF16 on CUDA; FP32 fallback",
        }
        write_json(output / "manifest.json", manifest)
        print(
            f"{backend}: {len(vectors)} x {dimensions}, unit norms verified ({elapsed:.1f}s)",
            flush=True,
        )
    manifest["status"] = "complete"
    manifest["completed_at_utc"] = datetime.now(UTC).isoformat()
    write_json(output / "validation.json", summary)
    write_json(output / "manifest.json", manifest)
    print(f"Saved: {output}", flush=True)


if __name__ == "__main__":
    main()
