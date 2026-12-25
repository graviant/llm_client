"""Контракт эталонной оценки и приёмка этапа 3 версии 0.7.0."""
from collections import Counter

import pytest

from rag_benchmark import read_fixture, run_benchmark


@pytest.fixture(scope="module")
def result():
    # Один полный повтор оценивания; контрольный замер времени отдельно, трижды.
    return run_benchmark(repeats=1)


def test_fixed_gold_and_corpus(result):
    spec = read_fixture()
    assert len(spec["cases"]) == 5
    assert sum(len(c["evidence"]) for c in spec["cases"]) == 19
    assert result["corpus"]["files"] == 32
    assert 20 < result["corpus"]["indexed_chunks"] < 1000
    assert result["corpus"]["all_manual_material_tokens"] > 5 * result["budget"]
    assert result["corpus"]["tokenizer"] == "cl100k_base"


def test_identical_budget_and_classification(result):
    for row in result["runs"]:
        counts = row["recall_counts"]
        assert 0 <= counts["1"] <= counts["5"] <= counts["10"] <= counts["20"] <= row["evidence_total"]
        assert len(row["delivered"]) == row["evidence_total"]
        reasons = Counter(row["delivered"].values())
        assert reasons["delivered"] <= counts["20"]
        assert reasons["candidate_limit"] == sum(rank is not None and rank > 20
                                                  for rank in row["evidence_ranks"].values())
        assert reasons["not_ranked"] + reasons["fts_missing"] == sum(
            rank is None for rank in row["evidence_ranks"].values())
        assert row["estimated_tokens"] + row["remaining_tokens"] == result["budget"]
        assert row["remaining_tokens"] >= 0 and row["candidates"] <= result["limit"]
        assert row["search"]["n"] == row["preview"]["n"] == 1
        assert row["search"]["min_ms"] > 0 and row["preview"]["min_ms"] > 0


def test_known_sources_history_and_profile_tests(result):
    for mode, control in result["controls"].items():
        exact = next(r for r in result["runs"] if r["mode"] == mode and r["case"] == "history"
                     and r["variant"] == "exact")
        assert exact["recall_counts"]["20"] >= 7
        assert control["targeted_pinned_evidence"] == 8
        assert control["pinned_estimated_tokens"] <= result["budget"]


def test_missing_fts_and_historical_evidence(result):
    fallback = next(r for r in result["runs"] if r["mode"] == "no_fts" and r["case"] == "past"
                    and r["variant"] == "exact")
    assert fallback["fts"] is False
    assert fallback["delivered"]["doc"] == "delivered"
    if result["native_fts"]:
        full = next(r for r in result["runs"] if r["mode"] == "fts" and r["case"] == "past"
                    and r["variant"] == "exact")
        assert full["delivered"]["answer"] == "delivered"
        assert fallback["delivered"]["answer"] == "fts_missing"
    else:
        assert fallback["delivered"]["answer"] == "not_ranked"


@pytest.mark.parametrize("mode", ["fts", "no_fts"])
def test_b07_and_exact_mandatory_overflow(result, mode):
    if mode == "fts" and not result["native_fts"]:
        pytest.skip("SQLite не содержит FTS5")
    control = result["controls"][mode]
    assert control["b07_limit1_included"] == 0
    assert control["b07_limit2_second"] is True
    assert control["mandatory_tokens"] - control["insufficient_budget"] == control["overflow"] == 7

