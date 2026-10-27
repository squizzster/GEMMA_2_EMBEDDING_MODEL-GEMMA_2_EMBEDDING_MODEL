# Ruth embedding experiment

Embed one KJV book with both existing CLI backends. Run from the project root:

```bash
cmake --build runtime/llama.cpp/build --target llama-tokenize -j 4
uv run python experiments/ruth_embeddings/run.py
```

The local source is `artifacts/resources/kjv-markdown-master/08 - Ruth - KJV.md`.
The script groups complete verses within each chapter, targeting at most
2,400 text characters per chunk, without overlap. It adds verse references,
removes Markdown headings/end markers, checks exact verse coverage, and
preflights both tokenizers against the 1,024-token limit. Qwen counts reserve
two tokens for special-token differences between its tokenization and
embedding tools; Gemma counts include its document prefix and special tokens.

Both runs use the shared CLI with document prompts, batch size 1, and full
normalized output dimensions. Qwen reloads once per chunk in the current
simple adapter. Each timestamped run stays outside Git:

```text
artifacts/embeddings/kjv/ruth/<UTC run id>/
  chunks.jsonl             # shared text, chunk IDs, references, token counts
  manifest.json            # source hash, model revisions, settings, run status
  validation.json          # dimensions, norms, timings, nearest chunk per model
  qwen/embeddings.json     # 4096-dimensional vectors, keyed by chunk ID
  qwen/run.log
  gemma/embeddings.json    # 768-dimensional vectors, keyed by chunk ID
  gemma/run.log
```

The nearest-chunk results are exploratory. Timing includes model loading and
depends on cache state; it is not a throughput benchmark. Vectors from the two
models are separate spaces and cannot be compared directly.

First completed run: `20261027T032055464161Z`, on 2026-10-27. All 85 verses
are covered exactly once in eight chunks. Qwen produced 8 × 4,096 vectors;
Gemma produced 8 × 768 vectors. All values are finite and norms are within
1e-6 of one. Qwen token upper bounds range from 117–622, and Gemma document
counts from 124–633; shorter chunks preserve chapter boundaries. Loading and
embedding took approximately 86 seconds for Qwen and 34 seconds for Gemma.

Before query evaluation, use the separately reviewed
[20-question adversarial benchmark](benchmark/README.md). Its expected answers
and evidence labels are frozen independently of retrieval results.
