# Working context

| Key | Value |
|---|---|
| Project | `GEMMA_2_EMBEDDING_MODEL` |
| Mode | EXP: rapid, evidence-led experimentation. |
| Runtime | Linux, Python >=3.12, `uv`; dependencies in `pyproject.toml` and `uv.lock`. |
| Active operation | Shared CLI verified; Ruth experiment completed with both models: 85 verses, 8 identical chunks, normalized 4096d/768d vectors. |
| Input selection | Official Qwen3-Embedding-8B Q5_K_M GGUF; google/embeddinggemma-2 text-only BF16. Revisions/checksum live in models.py. |
| Generated files | Local-only `models/`, `datasets/`, `artifacts/`, `runtime/`, and `/.tmp.*`. |
| Instructions | Work only within this project; follow the workspace AGENTS.md and these local guides. |
| Current direction | Explore the first Ruth embeddings in artifacts/embeddings/kjv/ruth/. Reproduction script: experiments/ruth_embeddings/run.py. Default one input and 1,024 tokens; Qwen reloads per input for batch size 1. |
| Creative direction | Let observed results guide the next adaptation. |
