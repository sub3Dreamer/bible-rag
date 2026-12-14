from unittest.mock import Mock

import pytest

from app.rag.query_router import QueryRouter


@pytest.fixture
def router():
    chunks = [dict(book_name="가상서", chapter=1, translation_id="krv", start_verse=i,
                   end_verse=i+4, chunk_id=str(i)) for i in (1, 6)]
    return QueryRouter(Mock(), Mock(), chunks[::-1], lookup=lambda c: c)


def test_reference(router):
    assert router.routed_search("가상서 1장 5절")[0] == "sqlite"
    assert [p["chunk_id"] for p in router.search("가상서1:5-6")] == ["1", "6"]
    assert router.routed_search("가상서1:5-6", k=1)[0] == "hybrid"
    router.lookup = lambda c: None
    assert router.routed_search("가상서1:5")[0] == "hybrid"


@pytest.mark.parametrize("question", ["가상서1:0", "가상서1:8-3", "가상서1:3-12",
                                      "가상서1:1과 가상서1:9", "일반 질문", "가상서1:3-2:1"])
def test_fallback(router, question):
    assert router.routed_search(question)[0] == "hybrid"


def test_quote(router):
    router.lexical.search.return_value = [1]
    assert router.routed_search("“가나다라” 찾아줘")[0] == "lexical"
    router.lexical.search.assert_called_once_with("가나다라", translation_id="krv", k=5)
    router.lexical.search.return_value = []
    assert router.routed_search('"가나다라"')[0] == "hybrid"


def test_literal(router):
    router.detect_literal = True
    router.lexical.search.return_value = [{"text": "가나다 라마바 사아"}]
    assert router.routed_search("가나다라마바사아 찾기")[0] == "lexical"
    assert router.routed_search("가나다라마바사 찾기")[0] == "hybrid"
