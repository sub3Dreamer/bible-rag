"""Restore whole event spans from KRV, independently of ranked child chunks."""
from contextlib import closing
from dataclasses import dataclass
import sqlite3

from app.rag.context_expansion import format_context
from app.utils.bible_verse import DB_PATH


@dataclass(frozen=True)
class EventContext:
    status: str
    passages: list[dict]
    tokens: int


def merged_ranges(spans):
    chapters = {}
    for span in spans:
        chapters.setdefault((span.book_id, span.chapter), []).append((span.start_verse, span.end_verse))
    for (book, chapter), intervals in chapters.items():
        merged = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        for start, end in merged:
            yield book, chapter, start, end


def restore_event(hits, children, spans, count_tokens, *, database=DB_PATH, budget=2048):
    """All or nothing. At least one retrieved child must anchor the selected event."""
    if budget <= 0:
        raise ValueError("Invalid context budget")
    anchors = {hit["chunk_id"] for hit in hits}
    if not any(c["chunk_id"] in anchors for c in children):
        return EventContext("no_anchor", [], 0)
    passages = []
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        for book, chapter, start, end in merged_ranges(spans):
            sources = sorted((c for c in children if c["translation_id"] == "krv"
                              and c["book_id"] == book and c["chapter"] == chapter
                              and c["start_verse"] <= end and c["end_verse"] >= start),
                             key=lambda c: c["start_verse"])
            cursor = start
            for source in sources:
                if max(start, source["start_verse"]) != cursor:
                    return EventContext("incomplete", [], 0)
                cursor = min(end, source["end_verse"]) + 1
            if cursor != end + 1:
                return EventContext("incomplete", [], 0)
            rows = db.execute(
                "SELECT verse, text FROM verses WHERE translation_id='krv' AND book_id=? "
                "AND chapter=? AND verse BETWEEN ? AND ? ORDER BY verse",
                (book, chapter, start, end)).fetchall()
            if len(rows) != end-start+1 or any(
                    n != start+i or not text or not text.strip() for i, (n, text) in enumerate(rows)):
                return EventContext("incomplete", [], 0)
            passages.append(dict(
                chunk_id=f"krv:{book}:{chapter}:{start}-{end}", translation_id="krv",
                book_id=book, book_name=sources[0]["book_name"], chapter=chapter,
                start_verse=start, end_verse=end,
                source_chunk_ids=[c["chunk_id"] for c in sources],
                text="\n".join(f"{n}. {text}" for n, text in rows)))
    if not passages:
        return EventContext("incomplete", [], 0)
    tokens = count_tokens(format_context(passages))
    if tokens > budget:
        return EventContext("over_budget", [], tokens)
    return EventContext("restored", passages, tokens)
