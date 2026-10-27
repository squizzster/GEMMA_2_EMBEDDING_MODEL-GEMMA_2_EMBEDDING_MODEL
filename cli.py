#!/usr/bin/env -S uv run --project . --script
"""Run from the project root: ./cli.py embed gemma 'Some text'."""

from gemma_2_embedding_model import main

if __name__ == "__main__":
    main()
