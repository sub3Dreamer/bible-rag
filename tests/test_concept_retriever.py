from unittest.mock import Mock

from app.rag.concept_retriever import ConceptRetriever, clauses, tags


def test_concept_and_event_cues():
    assert tags("슬기") == tags("지혜")
    assert "flood" not in tags("노아")
    assert "flood" in tags("노아 홍수")


def test_split_boundaries():
    assert clauses("하늘과 바다") == ["하늘", "바다"]
    assert clauses("하늘 그리고 바다") == ["하늘", "바다"]
    assert not clauses('"하늘과 바다"')
    assert not clauses("하늘? 바다? 나무? 산길?")
    assert not clauses("하늘?")


def test_tag_ranking_keeps_sources():
    rows = [dict(chunk_id="a", text="구름"), dict(chunk_id="b", text="슬기")]
    engine = Mock()
    engine.search.return_value = rows
    retriever = ConceptRetriever(engine, use_tags=True, decompose=False)
    assert retriever.search("지혜", k=1)[0]["chunk_id"] == "b"
    assert "rrf_score" not in rows[1]
    engine.search.assert_called_once_with("지혜", translation_id="krv", k=50)


def test_split_merges_duplicate_candidates():
    engine = Mock()
    row = dict(chunk_id="a", text="구름")
    engine.search.return_value = [row]
    retriever = ConceptRetriever(engine, use_tags=False, decompose=True)
    assert len(retriever.search("하늘과 바다")) == 1
    assert [call.args[0] for call in engine.search.call_args_list] == ["하늘과 바다", "하늘", "바다"]


def test_fallback_and_empty_request():
    engine = Mock()
    retriever = ConceptRetriever(engine, use_tags=True, decompose=True)
    assert retriever.search("하늘", k=0) == []
    assert retriever.search("하늘") is engine.search.return_value
    engine.search.assert_called_once_with("하늘", translation_id="krv", k=5)
