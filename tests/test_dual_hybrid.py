from unittest.mock import Mock

import pytest

from scripts.benchmark_dual_hybrid import DualHybrid


def engine(*ids):
    searcher = Mock()
    searcher.search.return_value = [dict(chunk_id=i) for i in ids]
    return searcher


def test_balanced_dense_votes_and_duplicate_removal():
    sources = engine("a", "a", "b"), engine("b", "a"), engine("c", "a")
    rows = DualHybrid(*sources).search("test", k=2)
    assert [row["chunk_id"] for row in rows] == ["a", "c"]
    assert rows[0]["rrf_score"] == pytest.approx(0.5 / 11 + 1.5 / 12)
    for source in sources:
        source.search.assert_called_once_with(question="test", translation_id="krv", k=50)


def test_zero_k_skips_all_encoders():
    sources = engine("a"), engine("b"), engine("c")
    assert DualHybrid(*sources).search("test", k=0) == []
    for source in sources:
        source.search.assert_not_called()
