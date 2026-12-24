from types import SimpleNamespace

from scripts.check_event_generalization import outcome


def test_parallel_range_and_fallback():
    item = dict(answerable=True, relevant_groups=[
        [dict(book_id=book, chapter=1, start_verse=4, end_verse=6)]
        for book in ("AAA", "BBB")])
    hit = SimpleNamespace(book_id="BBB", chapter=1, start_verse=6, end_verse=9)
    assert outcome(item, [hit]) == "hit"
    hit.start_verse = 7
    assert outcome(item, [hit]) == "wrong"
    assert outcome(item, []) == "miss"
    control = dict(answerable=False, category="multiple")
    assert outcome(control, [hit]) == "multiple"
    assert outcome(control, []) == "fallback"
