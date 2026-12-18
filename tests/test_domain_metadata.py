import sqlite3
from contextlib import closing

import pytest
from pydantic import ValidationError

from app.rag.domain_metadata import DomainEntry, PassageRange, validate_catalog


def span(start=1, end=3, chapter=1):
    return PassageRange(book_id="TST", chapter=chapter, start_verse=start, end_verse=end)


def entry(**changes):
    values = dict(event_id="sample", event_type="concept", title="Sample A",
                  aliases=("별명",), topics=("자비",), summary="합성 설명",
                  passage_ranges=(span(),), source="fixture", license="internal",
                  review_status="reviewed", version=1)
    return DomainEntry(**(values | changes))


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "synthetic.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE verses(translation_id TEXT, book_id TEXT, chapter INTEGER, verse INTEGER)")
        db.executemany("INSERT INTO verses VALUES (?, 'TST', 1, ?)",
                       [("krv", 1), ("krv", 2), ("krv", 3), ("other", 4)])
        db.execute("INSERT INTO verses VALUES ('krv', 'TST', 2, 1)")
    return path


@pytest.mark.parametrize("change", [
    {"aliases": ("ＳＡＭＰＬＥ   a",)}, {"topics": ("a", "A")},
    {"summary": " "}, {"source": ""}, {"license": " "}, {"version": True},
    {"review_status": "unknown"}, {"event_type": "unknown"}, {"text": "forbidden"},
    {"translation_id": "krv"}, {"passage_ranges": ()},
    {"passage_ranges": (span(3, 5), span())}, {"passage_ranges": (span(), span())},
])
def test_invalid_entry(change):
    with pytest.raises(ValidationError):
        entry(**change)


@pytest.mark.parametrize("start,end", [(0, 1), (3, 2), ("1", 3), (True, 1)])
def test_invalid_coordinates(start, end):
    with pytest.raises(ValidationError):
        span(start, end)


def test_review_and_collisions(database):
    first = entry(passage_ranges=(span(), span(1, 1, 2)))
    assert DomainEntry.model_validate_json(first.model_dump_json()) == first
    draft = entry(event_id="draft", title="Other", review_status="draft")
    rejected = entry(event_id="rejected", aliases=(), review_status="rejected",
                     passage_ranges=(span(2, 3),))
    result = validate_catalog([first, draft, rejected], database)
    assert result.reviewed == (first,)
    assert result.ambiguous_names == {"별명": ("sample", "draft"), "sample a": ("sample", "rejected")}
    assert result.shared_ranges == {span(): ("sample", "draft")}


def test_existing_tags_are_suggestions():
    assert entry(title="노아", aliases=("방주",)).suggested_tags() == ("mercy",)
    assert entry(title="노아 방주").suggested_tags() == ("flood", "mercy")


def test_duplicate_id_across_versions(database):
    with pytest.raises(ValueError, match="Duplicate event ID"):
        validate_catalog([entry(), entry(version=2)], database)


@pytest.mark.parametrize("sql", [
    "DELETE FROM verses WHERE verse=2",
    "INSERT INTO verses VALUES ('krv', 'TST', 1, 2)",
    "UPDATE verses SET verse=1 WHERE verse=2",
])
def test_missing_or_duplicate_internal_verse(database, sql):
    with closing(sqlite3.connect(database)) as db, db:
        db.execute(sql)
    with pytest.raises(ValueError, match="Missing or duplicate"):
        validate_catalog([entry()], database)


def test_translation_isolation(database):
    with pytest.raises(ValueError, match="Missing or duplicate"):
        validate_catalog([entry(passage_ranges=(span(1, 4),))], database)


def test_read_only_missing_database(tmp_path):
    path = tmp_path / "missing.db"
    with pytest.raises(sqlite3.OperationalError):
        validate_catalog([entry()], path)
    assert not path.exists()
