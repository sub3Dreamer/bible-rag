"""Offline draft audit. Print only counts, fingerprints, and record IDs."""
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from app.rag.domain_metadata import DomainEntry, validate_catalog
from app.utils.bible_verse import DB_PATH

CATALOG = Path(__file__).resolve().parents[1] / "data/domain/krv_v1.jsonl"


def load_entries(raw):
    entries = []
    for index, line in enumerate(raw.splitlines(), 1):
        try:
            entries.append(DomainEntry.model_validate_json(line))
        except ValueError:
            raise ValueError(f"Invalid record {index}") from None
    if not entries:
        raise ValueError("Empty catalog")
    return entries


def cues(value):
    # Two-syllable overlaps are review hints only, including for inflected words.
    return set(re.findall(r"(?=([가-힣]{2}))", value)) - {"비유", "대한", "하는", "에서", "으로"}


def audit(path, database):
    raw = path.read_bytes()
    entries = load_entries(raw)
    catalog = validate_catalog(entries, database)
    books = set()
    missing = {"title": [], "aliases": [], "summary": []}
    ranges = 0
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        expected = {row[0] for row in db.execute(
            "SELECT DISTINCT book_id FROM verses WHERE translation_id='krv'")}
        for entry in entries:
            for number, span in enumerate(entry.passage_ranges, 1):
                books.add(span.book_id)
                ranges += 1
                rows = db.execute(
                    "SELECT text FROM verses WHERE translation_id='krv' AND book_id=? "
                    "AND chapter=? AND verse BETWEEN ? AND ?",
                    (span.book_id, span.chapter, span.start_verse, span.end_verse))
                words = set()
                for (value,) in rows:
                    if not value or not value.strip():
                        raise ValueError(f"Empty verse: {entry.event_id}")
                    words.update(cues(value))
                fields = {"title": [entry.title], "aliases": entry.aliases, "summary": [entry.summary]}
                for field, labels in fields.items():
                    if any(not (cues(label) & words) for label in labels):
                        missing[field].append(f"{entry.event_id}/{number}")
    return dict(sha256=sha256(raw).hexdigest(), entries=len(entries), ranges=ranges,
                books=len(books), uncovered=len(expected - books),
                categories=Counter(e.event_type for e in entries),
                states=Counter(e.review_status for e in entries),
                reviewed=len(catalog.reviewed), ambiguous=len(catalog.ambiguous_names),
                shared=len(catalog.shared_ranges), tagged=sum(bool(e.suggested_tags()) for e in entries),
                no_overlap=missing)


if __name__ == "__main__":
    try:
        report = audit(CATALOG, DB_PATH)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    except (OSError, sqlite3.Error) as exc:
        raise SystemExit(type(exc).__name__) from None
    print(json.dumps(report))
    if report["books"] != 66 or report["uncovered"]:
        raise SystemExit(1)
