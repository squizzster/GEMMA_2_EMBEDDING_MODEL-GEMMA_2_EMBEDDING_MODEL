"""Check benchmark integrity; factual judgments remain in per-case source reviews."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import yaml

from gemma_2_embedding_model.models import ROOT

DIRECTORY = Path(__file__).resolve().parent
BENCHMARK = DIRECTORY / "ruth_adversarial_v1.yaml"
REVIEW_NAMES = (
    "independent_final_review.yaml",
    "source_evidence_review.yaml",
    "adversarial_fairness_review.yaml",
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def validate(*, draft=False):
    benchmark = load(BENCHMARK)
    scope = benchmark["scope"]
    source = ROOT / scope["source"]
    check(sha256(source) == scope["source_sha256"], "Source hash mismatch")
    chunk_file = ROOT / scope["chunk_file"]
    check(sha256(chunk_file) == scope["chunk_file_sha256"], "Chunk file hash mismatch")
    chunks = [json.loads(line) for line in chunk_file.read_text().splitlines()]
    chunk_ids = {row["chunk_id"] for row in chunks}
    check(
        len(chunk_ids) == len(chunks) == scope["chunk_count"],
        "Chunk IDs/count mismatch",
    )
    verses = {}
    chapter = None
    for line in source.read_text(encoding="utf-8").splitlines():
        if match := re.fullmatch(r"## Ruth Chapter (\d+)", line):
            chapter = int(match[1])
        elif match := re.fullmatch(r"(\d+) (.+)", line):
            verses[f"Ruth {chapter}:{int(match[1])}"] = match[2]
    check(len(verses) == scope["verses"] == 85, "Expected all 85 source verses")

    questions = benchmark["questions"]
    expected_ids = [f"RUTH-{number:02d}" for number in range(1, 21)]
    check(
        [row["id"] for row in questions] == expected_ids,
        "Require exactly 20 ordered unique IDs",
    )
    check(
        benchmark["design"]["question_count"] == len(questions),
        "Declared count mismatch",
    )
    check(len({row["question"] for row in questions}) == 20, "Duplicate question text")
    impossible = [
        row["id"] for row in questions if row["answerability"] == "not_stated"
    ]
    check(
        impossible
        == benchmark["design"]["fully_unanswerable_ids"]
        == ["RUTH-16", "RUTH-19"],
        "Impossible case mismatch",
    )
    controls = [row["id"] for row in questions if row["role"] == "obvious_control"]
    check(
        controls == benchmark["design"]["obvious_control_ids"], "Control case mismatch"
    )
    positive = 0
    quotation_count = 0
    for row in questions:
        case = row["id"]
        check(
            row["answerability"] in ("answerable", "not_stated"),
            f"{case}: invalid answerability",
        )
        for field in (
            "question",
            "expected_answer",
            "required_facts",
            "must_not_claim",
            "evidence",
            "trap",
        ):
            check(bool(row[field]), f"{case}: empty {field}")
        retrieval = row["retrieval"]
        groups = retrieval["sufficient_chunk_sets"]
        context = set(retrieval["context_chunk_ids"])
        check(context <= chunk_ids, f"{case}: unknown context chunk")
        if row["answerability"] == "answerable":
            positive += 1
            check(bool(groups), f"{case}: missing positive evidence")
        else:
            check(
                not groups and bool(row["absence_scope"]),
                f"{case}: missing absence scope or invalid positives",
            )
        group_sets = [set(group) for group in groups]
        for index, group in enumerate(groups):
            check(
                bool(group) and len(group) == len(set(group)),
                f"{case}: empty or repeated chunk set",
            )
            check(set(group) <= chunk_ids, f"{case}: unknown positive chunk")
            check(
                not any(
                    other <= set(group)
                    for other_index, other in enumerate(group_sets)
                    if other_index != index
                ),
                f"{case}: redundant sufficient superset",
            )
        supported_chunks = context | set().union(*group_sets)
        for evidence in row["evidence"]:
            ref = evidence["ref"]
            check(ref in verses, f"{case}: unknown verse {ref}")
            check(evidence["quote"] in verses[ref], f"{case}: inexact quote at {ref}")
            match = re.fullmatch(r"Ruth (\d+):(\d+)", ref)
            chapter, verse = map(int, match.groups())
            check(
                any(
                    chunk["chunk_id"] in supported_chunks
                    and chunk["chapter"] == chapter
                    and chunk["verse_start"] <= verse <= chunk["verse_end"]
                    for chunk in chunks
                ),
                f"{case}: evidence outside labeled chunks: {ref}",
            )
            if row["answerability"] == "not_stated":
                check(
                    evidence.get("role") == "context_only",
                    f"{case}: absence evidence mislabeled positive",
                )
            quotation_count += 1
    check(
        positive
        == benchmark["evaluation_contract"]["retrieval"][
            "positive_evidence_denominator"
        ]
        == 18,
        "Positive denominator mismatch",
    )

    if not draft:
        benchmark_hash = sha256(BENCHMARK)
        for name in REVIEW_NAMES:
            report = load(DIRECTORY / "reviews" / name)
            check(
                report["reviewed_benchmark_sha256"] == benchmark_hash,
                f"Stale review: {name}",
            )
            check(
                report["source_sha256"] == scope["source_sha256"],
                f"Review source mismatch: {name}",
            )
            check(report["verdict"] == "pass", f"Unresolved review: {name}")
            cases = report["per_case"]
            check(
                [case["id"] for case in cases] == expected_ids,
                f"Missing per-case reviews: {name}",
            )
            check(
                all(
                    case["verdict"] == "pass"
                    and case["answerability_verified"]
                    and case["notes"]
                    for case in cases
                ),
                f"Unresolved case review: {name}",
            )
        freeze = load(DIRECTORY / "freeze_v1.yaml")
        check(freeze["status"] == "frozen_before_evaluation", "Benchmark is not frozen")
        check(freeze["benchmark_sha256"] == benchmark_hash, "Frozen benchmark changed")
        check(
            freeze["evaluation_started"] is False,
            "Freeze ledger must record pre-evaluation state",
        )
        check(
            len(freeze["review_reports"]) == len(REVIEW_NAMES),
            "Freeze review count mismatch",
        )
        for review in freeze["review_reports"]:
            check(
                sha256(DIRECTORY / review["path"]) == review["sha256"],
                "Frozen review changed",
            )
    print(
        f"Validated: 20 questions, 18 answerable, 2 impossible, {quotation_count} exact evidence excerpts."
    )
    print(
        "Draft integrity only; independent review/freeze not checked."
        if draft
        else "All 60 per-case review verdicts pass; source, benchmark, review and freeze hashes match."
    )
    print(
        "This validator does not run embedding, retrieval or answer-generation evaluation."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--draft",
        action="store_true",
        help="Check data integrity before final reviews exist.",
    )
    arguments = parser.parse_args()
    validate(draft=arguments.draft)
