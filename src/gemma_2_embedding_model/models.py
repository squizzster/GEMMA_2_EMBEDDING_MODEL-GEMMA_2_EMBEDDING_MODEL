"""Pinned official model downloads, kept inside the project."""

import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QWEN_ID = "Qwen/Qwen3-Embedding-8B-GGUF"
QWEN_REVISION = "69d0e58a13e463cd99a9b83e3f5fee7c10265fab"
QWEN_FILE = "Qwen3-Embedding-8B-Q5_K_M.gguf"
QWEN_SHA256 = "022d33b4e2d97ef09a74feb13ef368cb7ca3a610ea2fb3e107199fa72c226e78"
GEMMA_ID = "google/embeddinggemma-2"
GEMMA_REVISION = "914f7f89142e33e77833254d9c9b90c3cef7303b"
QWEN_PATH = ROOT / "models" / "qwen" / QWEN_FILE
GEMMA_PATH = ROOT / "models" / "embeddinggemma-2"


def configure_hugging_face() -> None:
    # Set before importing HF libraries so downloads and caches stay local.
    os.environ.setdefault("HF_HOME", str(ROOT / "runtime" / "huggingface"))
    if not os.environ.get("HF_TOKEN"):
        for name in ("HUGGING_API", "HUGGING_FACE_API_TOKEN_KEY"):
            if os.environ.get(name):
                os.environ["HF_TOKEN"] = os.environ[name]
                break


def download(backend: str) -> Path:
    configure_hugging_face()
    from huggingface_hub import hf_hub_download, snapshot_download

    if backend == "qwen":
        path = Path(
            hf_hub_download(
                QWEN_ID,
                QWEN_FILE,
                revision=QWEN_REVISION,
                local_dir=QWEN_PATH.parent,
            )
        )
        with path.open("rb") as source:
            checksum = hashlib.file_digest(source, "sha256").hexdigest()
        if checksum != QWEN_SHA256:
            raise ValueError(
                f"Qwen SHA256 mismatch: {path}; remove it and download again"
            )
        return path
    return Path(
        snapshot_download(
            GEMMA_ID,
            revision=GEMMA_REVISION,
            local_dir=GEMMA_PATH,
            allow_patterns=[
                "*.json",
                "*.safetensors",
                "*.model",
                "*.jinja",
                "README.md",
            ],
        )
    )
