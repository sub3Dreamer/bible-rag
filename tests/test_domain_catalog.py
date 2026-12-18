from contextlib import closing
import json
import sqlite3

import pytest

from scripts.check_domain_catalog import CATALOG, audit, load_entries


def test_draft_inventory():
    entries = load_entries(CATALOG.read_bytes())
    assert len({e.event_id for e in entries}) == len(entries)
    assert {e.event_type for e in entries} == {"event", "concept", "parable"}
    assert len({s.book_id for e in entries for s in e.passage_ranges}) == 66
    assert all(e.review_status == "draft" for e in entries if e.license == "공개 조건 미확인")


@pytest.mark.parametrize("raw", [b"", b"private-input", b'{"text":"private-input"}'])
def test_invalid_input_stays_private(raw):
    with pytest.raises(ValueError) as exc:
        load_entries(raw)
    assert "private-input" not in str(exc.value)


def test_local_audit(tmp_path):
    path = tmp_path / "catalog.jsonl"
    db_path = tmp_path / "fixture.db"
    record = dict(event_id="sample", event_type="event", title="합성 제목",
                  aliases=["가상", "별칭"], topics=[], summary="합성 설명",
                  source="test", license="test", review_status="draft", version=1,
                  passage_ranges=[dict(book_id="TST", chapter=1, start_verse=1, end_verse=1)])
    path.write_text(json.dumps(record), encoding="utf8")
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("CREATE TABLE verses(translation_id, book_id, chapter, verse, text)")
        db.executemany("INSERT INTO verses VALUES (?, 'TST', 1, 1, ?)",
                       [("krv", "합성 가상 비공개"), ("other", "별칭")])
    report = audit(path, db_path)
    assert report["no_overlap"] == {"title": [], "aliases": ["sample/1"], "summary": []}
    assert report["reviewed"] == 0
    assert "비공개" not in str(report)
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("UPDATE verses SET text=' '")
    with pytest.raises(ValueError, match="Empty verse"):
        audit(path, db_path)
