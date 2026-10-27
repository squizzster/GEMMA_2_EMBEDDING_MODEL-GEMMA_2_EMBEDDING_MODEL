"""Check evidence-set scoring without loading models or running benchmark queries."""

from runpy import run_path

import pytest

from gemma_2_embedding_model.models import ROOT


@pytest.fixture(scope="module")
def score():
    module = run_path(
        str(ROOT / "experiments/ruth_embeddings/benchmark/run_question.py")
    )
    return module["score_ranking"]


@pytest.mark.parametrize(
    ("ranking", "gold", "expected", "first_rank"),
    [
        (["a", "b", "c"], [["a"]], {"1": True, "2": True, "3": True}, 1),
        (["a", "b", "c"], [["c"]], {"1": False, "2": False, "3": True}, 3),
        (["a", "b", "c"], [["a", "c"]], {"1": False, "2": False, "3": True}, 1),
        (["a", "b", "c"], [["a", "c"], ["b"]], {"1": False, "2": True, "3": True}, 1),
        (["a", "b", "c"], [["missing"]], {"1": False, "2": False, "3": False}, None),
    ],
)
def test_complete_sets_not_just_first_relevant_hit(
    score, ranking, gold, expected, first_rank
):
    result = score(ranking, gold)
    assert result["full_evidence_at_k"] == expected
    assert result["first_relevant_rank"] == first_rank


def test_unanswerable_case_does_not_get_automatic_success(score):
    assert score(["a", "b"], []) == {
        "full_evidence_at_k": None,
        "first_relevant_rank": None,
    }
