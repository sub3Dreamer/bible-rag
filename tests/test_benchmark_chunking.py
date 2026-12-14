import pytest

from app.ingestion.chunker import chunk_verses
from app.rag.bm25_retriever import BM25Retriever
from scripts.benchmark_chunking import at_budget, distinct_verses, CONFIGS


def verses(n, chapter=1):
    return [dict(translation_id="krv", book_id="X", book_name="X", chapter=chapter,
                 verse=i, text=f"token{i}", source="synthetic") for i in range(1, n + 1)]


@pytest.mark.parametrize("size,overlap", CONFIGS.values())
def test_preserve_coverage_and_boundaries(size, overlap):
    chunks = chunk_verses(verses(11)[::-1] + verses(2, 2), size, overlap=overlap)
    assert len(list(distinct_verses(chunks))) == 13
    assert chunks[-1]["chunk_id"] == "krv:X:2:1-2"
    assert all(c["end_verse"] - c["start_verse"] < size for c in chunks)
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)


def test_default_and_overlap_tail():
    assert [c["chunk_id"] for c in chunk_verses(verses(8))] == ["krv:X:1:1-5", "krv:X:1:6-8"]
    chunks = chunk_verses(verses(8), 5, overlap=2)
    assert [c["chunk_id"] for c in chunks] == ["krv:X:1:1-5", "krv:X:1:4-8"]
    assert BM25Retriever(chunks=chunks).chunks is chunks


@pytest.mark.parametrize("overlap", [-1, 5, 6])
def test_invalid_overlap(overlap):
    with pytest.raises(ValueError):
        chunk_verses(verses(5), overlap=overlap)


def test_verse_limit_deduplicates_and_clips():
    chunks = chunk_verses(verses(40), 5, overlap=2)
    gold = {"relevant_groups": [[dict(book_id="X", chapter=1, start_verse=25, end_verse=26)]]}
    row = at_budget(chunks, gold)
    assert row["top5_unique"] == 17
    assert row["top5_duplicates"] == 8
    assert row["verse_recall"] == .5
    assert row["verse_rr"] == 1 / 25
    assert not row["full_coverage"]
    assert at_budget(chunks, gold, 26)["full_coverage"]
    with pytest.raises(ValueError):
        at_budget(chunks[:1], gold)


def test_budget_does_not_see_next_verse():
    gold = {"relevant_verses": [dict(book_id="X", chapter=1, start_verse=26, end_verse=26)]}
    assert not at_budget(chunk_verses(verses(40), 10), gold)["hit"]
