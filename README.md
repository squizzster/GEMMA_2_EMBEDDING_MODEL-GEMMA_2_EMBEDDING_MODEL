# GEMMA_2_EMBEDDING_MODEL

Experimental workspace for Gemma 2 embedding model exploration.

Development mode: **EXP** — rapid, evidence-led experimentation. Run a
representative case, observe behavior, make the smallest useful adaptation,
and run again.

The Python project and command are initialized. Embedding generation is not
implemented yet; the model checkpoint, input data, and evaluation task remain
to be selected.

Requires Linux, Python 3.12+, and `uv`.

```bash
uv sync --locked
uv run --locked gemma-2-embedding-model
```

Source lives in `src/gemma_2_embedding_model/`; working guidance lives in
`docs/agents/`. Keep downloaded models in `models/`, local data in `datasets/`,
generated output in `artifacts/`, and runtime state in `runtime/`. These
directories and `/.tmp.*` are excluded from version control.

Next: select a checkpoint and representative input, then run and evaluate the
first embedding experiment.
