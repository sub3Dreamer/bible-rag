from contextlib import closing
import sqlite3

import pytest

from app.rag.domain_metadata import PassageRange
from app.rag.event_context import restore_event


def span(a, b, chapter=1):
    return PassageRange(book_id="TST", chapter=chapter, start_verse=a, end_verse=b)


@pytest.fixture
def sample(tmp_path):
    database = tmp_path / "test.db"
    children = []
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("CREATE TABLE verses(translation_id, book_id, chapter, verse, text)")
        for chapter in (1, 2):
            db.executemany("INSERT INTO verses VALUES ('krv','TST',?,?,?)",
                           [(chapter, n, f"v{n}") for n in range(1, 11)])
            for n in (1, 6):
                children.append(dict(chunk_id=f"{chapter}-{n}", book_id="TST", book_name="sample",
                                     translation_id="krv", chapter=chapter, start_verse=n, end_verse=n+4))
        db.execute("INSERT INTO verses VALUES ('other','TST',1,4,'excluded')")
    return database, children


def test_restore_overlap_gap_and_multiple_chapters(sample):
    database, rows = sample
    spans = [span(6, 7), span(4, 6), span(9, 9), span(2, 3, 2)]
    result = restore_event(rows[:1], rows, spans, len, database=database)
    assert result.status == "restored"
    assert [p["chunk_id"] for p in result.passages] == [
        "krv:TST:1:4-7", "krv:TST:1:9-9", "krv:TST:2:2-3"]
    assert result.passages[0]["source_chunk_ids"] == ["1-1", "1-6"]
    assert result.passages[0]["text"] == "4. v4\n5. v5\n6. v6\n7. v7"
    assert rows[0]["start_verse"] == 1


def test_budget_boundary_never_returns_partial_context(sample):
    database, rows = sample
    args = (rows[:1], rows, [span(1, 10), span(2, 3, 2)], len)
    size = restore_event(*args, database=database).tokens
    assert restore_event(*args, database=database, budget=size).status == "restored"
    limited = restore_event(*args, database=database, budget=size-1)
    assert limited.status == "over_budget" and not limited.passages


@pytest.mark.parametrize("sql", [
    "DELETE FROM verses WHERE verse=5",
    "UPDATE verses SET text=' ' WHERE verse=6",
    "INSERT INTO verses VALUES ('krv','TST',1,5,'duplicate')",
])
def test_invalid_verse_rejects_entire_event(sample, sql):
    database, rows = sample
    with closing(sqlite3.connect(database)) as db, db:
        db.execute(sql)
    result = restore_event(rows, rows, [span(1, 2), span(4, 7)], len, database=database)
    assert result.status == "incomplete" and not result.passages


def test_missing_child_or_anchor(sample):
    database, rows = sample
    assert restore_event([], rows, [span(5, 6)], len, database=database).status == "no_anchor"
    assert restore_event(rows, rows[:1], [span(5, 6)], len, database=database).status == "incomplete"
