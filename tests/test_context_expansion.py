import pytest

from app.rag.context_expansion import ContextBuilder, format_context


def chunk(i, chapter=1):
    return dict(chunk_id=f"x:X:{chapter}:{i}-{i+4}", translation_id="x", book_id="X",
                chapter=chapter, start_verse=i, end_verse=i+4, text="sample")


def test_order_dedup_and_chapter_boundary():
    a, b, c, d = chunk(1), chunk(6), chunk(11), chunk(1, 2)
    builder = ContextBuilder([c, b, a, d], len)
    assert builder.build([b, c, b], "adjacent", 1000)[0] == [b, c, a]
    assert builder.build([c], "parent", 1000)[0] == [c]
    assert builder.build([b], "parent", 1000)[0] == [b, a]
    assert builder.build([a], "top5", 1000)[0] == [a]


def test_format_and_budget():
    a, b = chunk(1), chunk(6)
    builder = ContextBuilder([a, b], len)
    expected = "[자료 1]\n출처: x:X:1:1-5\n내용: sample"
    assert format_context([a]) == expected
    assert builder.build([a], "adjacent", len(expected)) == ([a], len(expected))
    assert builder.build([a], "parent", len(expected)-1) == ([], 0)
    assert builder.build([], "top5", 100) == ([], 0)


def test_reject_overlap():
    with pytest.raises(ValueError):
        ContextBuilder([chunk(1), chunk(4)], len)
