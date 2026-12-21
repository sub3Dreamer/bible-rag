from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.rag.event_hybrid import EventChunks, EventHybrid
from app.rag.event_retriever import EventHit
from app.rag.domain_metadata import PassageRange
from app.rag.fusion import reciprocal_rank_fusion
from app.rag.hybrid_retriever import HybridRetriever


def chunk(start):
    return dict(chunk_id=str(start), translation_id="krv", book_id="TST", chapter=1,
                start_verse=start, end_verse=start+4, text="source")


def mapping(starts=(6, 1)):
    ranges = tuple(PassageRange(book_id="TST", chapter=1, start_verse=a, end_verse=b)
                   for a, b in [(2, 3), (5, 7)])
    hit = EventHit("e", ranges)
    events = SimpleNamespace(hits=[hit], select=lambda q, p: [hit] if q in ("name", "alias") else [])
    entry = SimpleNamespace(event_id="e", title="name", aliases=("alias",), review_status="reviewed")
    return EventChunks(events, [chunk(i) for i in starts], [entry])


def test_source_order_and_deduplication():
    engine = EventHybrid(Mock(), mapping(), "route")
    assert engine.search("name") == [chunk(1), chunk(6)]
    assert engine.search("name", k=1) == [chunk(1)]
    assert engine.search("name", k=0) == []


@pytest.mark.parametrize("starts", [(1,), (1, 5), (1, 7)])
def test_bad_chunk_coverage(starts):
    with pytest.raises(ValueError):
        mapping(starts)


@pytest.mark.parametrize("mode", ["route", "rrf", "weighted", "expand"])
def test_no_event_preserves_original_search(mode):
    hybrid = Mock()
    result = EventHybrid(hybrid, mapping(), mode).search("unknown", k=3)
    hybrid.search.assert_called_once_with("unknown", translation_id="krv", k=3)
    assert result is hybrid.search.return_value


def test_event_weight_and_candidate_depth():
    dense, lexical = Mock(), Mock()
    dense.search.return_value = [chunk(11)]
    lexical.search.return_value = [chunk(16)]
    hybrid = HybridRetriever(dense, lexical)
    for mode, first in (("rrf", "11"), ("weighted", "1")):
        rows = EventHybrid(hybrid, mapping(), mode).search("name")
        assert rows[0]["chunk_id"] == first
        assert len({r["chunk_id"] for r in rows}) == len(rows) == 4
        assert dense.search.call_args.kwargs["k"] == lexical.search.call_args.kwargs["k"] == 50


def test_expansion_adds_only_alternative_query():
    hybrid = Mock(candidate_k=50, rrf_k=10)
    hybrid.search.side_effect = [[chunk(1)], [chunk(1)]]
    result = EventHybrid(hybrid, mapping(), "expand").search("alias")
    assert [c.args[0] for c in hybrid.search.call_args_list] == ["alias", "name"]
    assert len(result) == 1 and result[0]["text"] == "source"


@pytest.mark.parametrize("weights", [(), (0,), (float("nan"),), (-1,)])
def test_invalid_weights(weights):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[chunk(1)]], weights=weights)
