"""One CLI for model downloads and local text embeddings."""

import argparse
import json
import sys
from pathlib import Path

from .models import GEMMA_ID, GEMMA_REVISION, QWEN_ID, QWEN_REVISION, download


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate local, L2-normalized text embeddings."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser(
        "download", help="Download pinned official weights into models/."
    )
    fetch.add_argument("backend", choices=["qwen", "gemma"])
    embed = commands.add_parser(
        "embed", help="Embed one or more texts, one input at a time."
    )
    embed.add_argument("backend", choices=["qwen", "gemma"])
    embed.add_argument(
        "texts", nargs="+", help="Each quoted argument is one input/chunk."
    )
    embed.add_argument(
        "--kind", choices=["document", "query", "similarity"], default="document"
    )
    embed.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Token limit including prefixes (default: 1024).",
    )
    embed.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda:0"],
        default="auto",
        help="Gemma device.",
    )
    embed.add_argument(
        "--gpu-layers", type=int, default=99, help="Qwen layers on GPU; use 0 for CPU."
    )
    embed.add_argument("--output", type=Path, help="Write JSON here instead of stdout.")
    args = parser.parse_args()
    try:
        if args.command == "download":
            print(download(args.backend))
            return
        if not 1 <= args.max_tokens <= (8192 if args.backend == "gemma" else 32768):
            parser.error(
                "--max-tokens must be positive and within the model context window"
            )
        if any(not text.strip() for text in args.texts):
            parser.error("Texts must not be empty")
        from .embedding import gemma, qwen

        vectors = (
            qwen(args.texts, args.kind, args.max_tokens, args.gpu_layers)
            if args.backend == "qwen"
            else gemma(args.texts, args.kind, args.max_tokens, args.device)
        )
        payload = {
            "backend": args.backend,
            "model": QWEN_ID if args.backend == "qwen" else GEMMA_ID,
            "revision": QWEN_REVISION if args.backend == "qwen" else GEMMA_REVISION,
            "dimensions": 4096 if args.backend == "qwen" else 768,
            "normalized": True,
            "kind": args.kind,
            "data": [
                {"text": text, "embedding": vector}
                for text, vector in zip(args.texts, vectors, strict=True)
            ],
        }
        output = json.dumps(payload, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(output, encoding="utf-8")
        else:
            sys.stdout.write(output)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f"error: {error}\n")
