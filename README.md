# GEMMA_2_EMBEDDING_MODEL

Simple local text embeddings through one CLI, with two backends:

| Backend | Official weights | Runtime | Output |
| --- | --- | --- | --- |
| `qwen` | `Qwen/Qwen3-Embedding-8B-GGUF`, exact `Qwen3-Embedding-8B-Q5_K_M.gguf` | llama.cpp, last-token pooling | 4,096 dimensions, L2 normalized |
| `gemma` | `google/embeddinggemma-2` | SentenceTransformers, text encoder only, BF16 on supported CUDA GPUs; FP32 otherwise | 768 dimensions, L2 normalized |

Development mode: **EXP** — rapid, evidence-led experimentation. Run a
representative case, observe behavior, make the smallest useful adaptation,
and run again.

Requires Linux, Python 3.12+, and `uv`. The default GPU is device 0. This
workspace has an RTX 3060 with 12 GB VRAM.

```bash
uv sync --locked
./scripts/setup_llama.sh -DCUDAToolkit_ROOT=/usr/local/cuda -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=86
./cli.py download qwen
./cli.py download gemma

./cli.py embed qwen "A company develops accounting software."
./cli.py embed gemma "A company develops accounting software."

./cli.py embed gemma "Find accounting software companies" --kind query --output artifacts/query-gemma.json
./cli.py embed qwen "A company develops accounting software." "A company manufactures aircraft." --output artifacts/documents-qwen.json
```

The installed entry point `uv run gemma-2-embedding-model` accepts the same
arguments as `./cli.py`. Run the shim from this project root.

Each quoted text is one input. Start with 512–1,024-token chunks. The default
limit is 1,024 tokens, including model prefixes and special tokens; longer
inputs fail rather than silently truncating. There is no automatic chunking.
Use `--max-tokens 512` to reduce the limit. Both backends process one input at
a time; the simple Qwen adapter reloads the model for each input. Query/document pairs
must use the same backend: the two vector spaces cannot be compared directly.

`--kind document` is the default. Use `--kind query` for search queries, and
`--kind similarity` for both sides of a symmetric similarity comparison.
Gemma uses Google's documented task prefixes; Qwen adds its retrieval
instruction to queries and leaves documents/similarity inputs unprefixed.
JSON output includes model identity, pinned revision, dimensions, input text,
and the complete vectors. Model diagnostics stay on stderr or in
`runtime/qwen-last-run.log`.

Model downloads are pinned in `src/gemma_2_embedding_model/models.py`. The
Qwen download command verifies the official SHA256:
`022d33b4e2d97ef09a74feb13ef368cb7ca3a610ea2fb3e107199fa72c226e78`
(5,422,342,464 bytes). Missing weights download on first use. Hugging Face
authentication recognizes `HF_TOKEN`, `HUGGING_API`, and
`HUGGING_FACE_API_TOKEN_KEY`; tokens are never written into project files.
Google distributes one multimodal weight file, so the download includes all
weights, while loading disables the vision/audio encoders. BF16 text weights
are approximately 0.54 GB; runtime memory is higher. FP16 is never selected.
Pillow and torchvision are installed because the library initializes the
checkpoint's multimodal processor even for text-only inference.

The setup script pins llama.cpp and builds inside `runtime/llama.cpp`.
For CPU-only use, build with `GGML_CUDA=OFF ./scripts/setup_llama.sh`, then
pass `--gpu-layers 0` to Qwen or `--device cpu` to Gemma.

Source lives in `src/gemma_2_embedding_model/`; working guidance lives in
`docs/agents/`. Downloaded weights (`models/`), data (`datasets/`), output
(`artifacts/`), caches/builds/logs (`runtime/`), and `/.tmp.*` stay outside Git.

The first book experiment is [Ruth](experiments/ruth_embeddings/README.md):
85 verses in eight shared, chapter-bounded chunks, successfully embedded with
both models. Runs live in `artifacts/embeddings/kjv/ruth/<UTC run id>/`, with
shared chunks, a source/model manifest, per-backend vectors, and validation.

The [Ruth benchmark](experiments/ruth_embeddings/benchmark/README.md) defines
20 reviewed questions and supports running one original question against both
embedding sets. Current tests use only those originals; the separate a/b/c
wording candidates remain an unapproved draft excluded from testing.

Checks:

```bash
uv run pytest -q
uv run ruff check src tests cli.py experiments/ruth_embeddings
uv run ruff format --check src tests cli.py experiments/ruth_embeddings
```

Verified on 2026-10-27 with three short texts on this RTX 3060: both backends
returned finite vectors of the expected dimension with unit L2 norm. Related
versus unrelated cosine scores were 0.650 / 0.282 for Qwen and 0.889 / 0.699 for
Gemma. This is a smoke check, not a quality benchmark; scores across backends
are not directly comparable. Local vectors and the check summary are in
`artifacts/`. Fifteen automated contract and retrieval-scoring tests pass.

Official references: [Qwen GGUF model card](https://huggingface.co/Qwen/Qwen3-Embedding-8B-GGUF),
[EmbeddingGemma 2 model card](https://huggingface.co/google/embeddinggemma-2),
[llama.cpp](https://github.com/ggml-org/llama.cpp).
