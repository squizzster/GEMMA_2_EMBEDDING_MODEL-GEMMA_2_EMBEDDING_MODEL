"""Two runtimes behind one normalized embedding contract."""

import json
import math
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from .models import GEMMA_PATH, QWEN_PATH, ROOT, configure_hugging_face, download


def normalize(vector: list[float], dimensions: int) -> list[float]:
    if len(vector) != dimensions or not all(math.isfinite(v) for v in vector):
        raise ValueError(f"Expected {dimensions} finite embedding values")
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        raise ValueError("Model returned a zero embedding")
    return [v / norm for v in vector]


def qwen(
    texts: list[str], kind: str, max_tokens: int, gpu_layers: int
) -> list[list[float]]:
    binary = ROOT / "runtime/llama.cpp/build/bin/llama-embedding"
    executable = str(binary) if binary.is_file() else shutil.which("llama-embedding")
    if not executable:
        raise ValueError(
            "llama-embedding is missing; run ./scripts/setup_llama.sh first"
        )
    path = QWEN_PATH if QWEN_PATH.is_file() else download("qwen")
    prompts = [
        f"Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: {text}"
        if kind == "query"
        else text
        for text in texts
    ]
    separator = f"<split-{uuid.uuid4().hex}>"
    runtime = ROOT / "runtime"
    runtime.mkdir(exist_ok=True)
    vectors = []
    with tempfile.TemporaryDirectory(prefix="embedding-", dir=runtime) as temporary:
        prompt_file = Path(temporary) / "prompts.txt"
        command = [
            executable,
            "--model",
            str(path),
            "--file",
            str(prompt_file),
            "--pooling",
            "last",
            "--embd-normalize",
            "2",
            "--embd-output-format",
            "json",
            "--embd-separator",
            separator,
            "--ctx-size",
            str(max_tokens),
            "--batch-size",
            str(max_tokens),
            "--ubatch-size",
            str(max_tokens),
            "--parallel",
            "1",
            "--gpu-layers",
            str(gpu_layers),
            "--no-warmup",
            "--no-escape",
        ]
        # llama-embedding may combine prompts even with --parallel 1.
        # One invocation per input keeps the initial workload at batch size 1.
        for prompt in prompts:
            prompt_file.write_text(prompt, encoding="utf-8")
            completed = subprocess.run(
                command, check=False, capture_output=True, text=True, cwd=ROOT
            )
            log = runtime / "qwen-last-run.log"
            log.write_text(completed.stderr, encoding="utf-8")
            if completed.returncode:
                raise ValueError(
                    f"llama.cpp failed (exit {completed.returncode}); see {log}"
                )
            try:
                rows = json.loads(completed.stdout)["data"]
                if len(rows) != 1:
                    raise ValueError("Expected exactly one embedding")
                vectors.append(normalize(rows[0]["embedding"], 4096))
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(
                    f"Invalid llama.cpp embedding output; see {log}: {error}"
                ) from error
    return vectors


def gemma(
    texts: list[str], kind: str, max_tokens: int, device: str
) -> list[list[float]]:
    configure_hugging_face()
    import torch
    from sentence_transformers import SentenceTransformer

    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if device != "cpu" and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    path = (
        GEMMA_PATH
        if (GEMMA_PATH / "model.safetensors").is_file()
        else download("gemma")
    )
    model = SentenceTransformer(
        str(path),
        device=device,
        model_kwargs={"torch_dtype": dtype},
        config_kwargs={"vision_config": None, "audio_config": None},
    )
    prefix = {
        "query": "task: search result | query: ",
        "document": "title: none | text: ",
        "similarity": "task: sentence similarity | query: ",
    }[kind]
    prompts = [prefix + text for text in texts]
    for index, prompt in enumerate(prompts):
        length = len(model.tokenizer(prompt)["input_ids"])
        if length > max_tokens:
            raise ValueError(
                f"Input {index + 1} has {length} tokens; limit is {max_tokens}. Split it first."
            )
    model.max_seq_length = max_tokens
    vectors = model.encode(
        prompts,
        prompt="",
        batch_size=1,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return [normalize(vector.tolist(), 768) for vector in vectors]
