from unittest.mock import Mock

import pytest

from app.rag.reranker import RerankedRetriever


def test_order_and_ties():
    hybrid, model = Mock(), Mock()
    rows = [dict(text=str(i), chunk_id=str(i), rrf_score=1) for i in range(3)]
    hybrid.search.return_value = rows
    model.predict.return_value = [-1, 2, 2]
    result = RerankedRetriever(hybrid, model, 10).search("test", k=2)
    assert [r["chunk_id"] for r in result] == ["1", "2"]
    assert all("rerank_score" not in r for r in rows)
    hybrid.search.assert_called_once_with("test", translation_id="krv", k=10)
    model.predict.assert_called_once_with(
        [("test", str(i)) for i in range(3)], batch_size=8, show_progress_bar=False
    )


@pytest.mark.parametrize("scores", [[], [float("nan")], [1, 2]])
def test_invalid_scores(scores):
    hybrid, model = Mock(), Mock()
    hybrid.search.return_value = [dict(text="test")]
    model.predict.return_value = scores
    with pytest.raises(ValueError):
        RerankedRetriever(hybrid, model, 5).search("test")


def test_empty_candidates():
    hybrid, model = Mock(), Mock()
    hybrid.search.return_value = []
    engine = RerankedRetriever(hybrid, model, 10)
    assert engine.search("test", k=0) == []
    hybrid.search.assert_not_called()
    assert engine.search("test") == []
    model.predict.assert_not_called()
