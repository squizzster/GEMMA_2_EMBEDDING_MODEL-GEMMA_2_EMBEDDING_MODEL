"""Fast contract checks; real model smoke results live in artifacts/."""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gemma_2_embedding_model.cli import main
from gemma_2_embedding_model.embedding import normalize


@pytest.mark.parametrize(
    "vector", [[0.0, 0.0], [float("nan"), 1.0], [float("inf"), 1.0], [1.0]]
)
def test_invalid_embeddings_are_rejected(vector):
    with pytest.raises(ValueError):
        normalize(vector, 2)


def test_normalization_has_unit_length():
    assert math.isclose(math.dist(normalize([3.0, 4.0], 2), [0.0, 0.0]), 1.0)


@pytest.mark.parametrize(
    "arguments",
    [["embed", "qwen", " "], ["embed", "gemma", "text", "--max-tokens", "8193"]],
)
def test_invalid_input_fails_before_loading_models(monkeypatch, arguments):
    monkeypatch.setattr(sys, "argv", ["embed", *arguments])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


def test_cli_preserves_text_and_emits_normalized_json(monkeypatch, capsys):
    def embed(texts, kind, max_tokens, gpu_layers):
        assert texts == ["first\nsecond", "other"]
        assert kind == "query"
        return [[1.0] + [0.0] * 4095 for _ in texts]

    monkeypatch.setattr("gemma_2_embedding_model.embedding.qwen", embed)
    monkeypatch.setattr(
        sys,
        "argv",
        ["embed", "embed", "qwen", "first\nsecond", "other", "--kind", "query"],
    )
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["dimensions"] == 4096
    assert result["data"][0]["text"] == "first\nsecond"
    assert len(result["data"]) == 2


def test_qwen_keeps_multiline_inputs_separate_at_batch_size_one(monkeypatch, tmp_path):
    from gemma_2_embedding_model import embedding

    model = tmp_path / "weights.gguf"
    model.touch()
    monkeypatch.setattr(embedding, "ROOT", tmp_path)
    monkeypatch.setattr(embedding, "QWEN_PATH", model)
    monkeypatch.setattr(embedding.shutil, "which", lambda _: "llama-embedding")
    observed = []

    def run(command, **kwargs):
        prompt = Path(command[command.index("--file") + 1]).read_text()
        observed.append(prompt)
        assert command[command.index("--pooling") + 1] == "last"
        payload = {"data": [{"embedding": [2.0] + [0.0] * 4095}]}
        return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

    monkeypatch.setattr(embedding.subprocess, "run", run)
    vectors = embedding.qwen(["first\nsecond", "other"], "document", 1024, 99)
    assert observed == ["first\nsecond", "other"]
    assert len(vectors) == 2
    assert vectors[0][0] == 1.0
