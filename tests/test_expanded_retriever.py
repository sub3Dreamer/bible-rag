from unittest.mock import Mock

import pytest

from app.rag.expanded_retriever import ExpandedRetriever, expand


@pytest.mark.parametrize("question", ["가상서 1:2 믿음", "‘믿음’", "슬기 지혜", "일반 질문"])
def test_preserve(question):
    engine = Mock()
    assert expand(question) == question
    ExpandedRetriever(engine, combine=True).search(question)
    engine.search.assert_called_once_with(question, translation_id="krv", k=5)


def test_literals_only_and_limit():
    assert expand("용서") == "용서 사함"
    assert expand("믿음 기도 사랑 슬기") == "믿음 기도 사랑 슬기 믿다 애정 지혜"


def test_combined_orders_shared_candidate_first():
    engine = Mock()
    a, b, c = ({"chunk_id": i} for i in "abc")
    engine.search.side_effect = [[a, b], [c, b]]
    rows = ExpandedRetriever(engine, combine=True).search("슬기", k=1)
    assert [p["chunk_id"] for p in rows] == ["b"]
    assert [call.args[0] for call in engine.search.call_args_list] == ["슬기", "슬기 지혜"]
