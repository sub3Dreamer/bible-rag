"""Search metadata only. Passage coordinates are independent of translation."""
import sqlite3
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.rag.concept_retriever import tags

Label = Annotated[str, Field(min_length=1)]
Number = Annotated[int, Field(gt=0, le=2**63 - 1)]


def name_key(name: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", name).casefold().split())


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True,
                              str_strip_whitespace=True, hide_input_in_errors=True)


class PassageRange(_Record):
    book_id: Label
    chapter: Number
    start_verse: Number
    end_verse: Number

    @model_validator(mode="after")
    def check_order(self) -> Self:
        if self.start_verse > self.end_verse:
            raise ValueError("Reversed verse range")
        return self


class DomainEntry(_Record):
    event_id: str = Field(pattern=r"^[a-z][a-z0-9_-]*$")
    event_type: Literal["event", "parable", "concept"]
    title: Label
    aliases: tuple[Label, ...]
    topics: tuple[Label, ...]
    summary: Label
    passage_ranges: tuple[PassageRange, ...] = Field(min_length=1)
    source: Label
    license: Label
    review_status: Literal["draft", "reviewed", "rejected"]
    version: Number

    @model_validator(mode="after")
    def check_duplicates(self) -> Self:
        for labels in ((self.title, *self.aliases), self.topics):
            if len(set(map(name_key, labels))) != len(labels):
                raise ValueError("Duplicate normalized name or topic")
        previous = None
        for span in sorted(self.passage_ranges, key=lambda s: (s.book_id, s.chapter, s.start_verse)):
            if (previous and previous.book_id == span.book_id and previous.chapter == span.chapter
                    and previous.end_verse >= span.start_verse):
                raise ValueError("Overlapping ranges within one entry")
            previous = span
        return self

    def suggested_tags(self) -> tuple[str, ...]:
        # Evaluate each field separately so unrelated cues cannot form an event.
        fields = (self.title, *self.aliases, *self.topics, self.summary)
        return tuple(sorted({tag for field in fields for tag in tags(field)}))


@dataclass(frozen=True)
class Catalog:
    translation_id: str
    reviewed: tuple[DomainEntry, ...]
    ambiguous_names: dict[str, tuple[str, ...]]
    shared_ranges: dict[PassageRange, tuple[str, ...]]


def validate_catalog(entries: Iterable[DomainEntry], db_path: Path, *,
                     translation_id: Literal["krv"] = "krv") -> Catalog:
    """Check every referenced verse number, including interior gaps and duplicates."""
    if translation_id != "krv":
        raise ValueError("Unsupported translation")
    seen = set()
    reviewed = []
    names = defaultdict(list)
    ranges = defaultdict(list)
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for entry in entries:
            if entry.event_id in seen:
                raise ValueError(f"Duplicate event ID: {entry.event_id}")
            seen.add(entry.event_id)
            for span in entry.passage_ranges:
                if span not in ranges:
                    count, distinct = db.execute(
                        "SELECT COUNT(*), COUNT(DISTINCT verse) FROM verses "
                        "WHERE translation_id=? AND book_id=? AND chapter=? "
                        "AND verse BETWEEN ? AND ? AND typeof(verse)='integer'",
                        (translation_id, span.book_id, span.chapter, span.start_verse, span.end_verse),
                    ).fetchone()
                    if count != distinct or distinct != span.end_verse - span.start_verse + 1:
                        raise ValueError(f"Missing or duplicate verse: {entry.event_id}")
                ranges[span].append(entry.event_id)
            for name in (entry.title, *entry.aliases):
                names[name_key(name)].append(entry.event_id)
            if entry.review_status == "reviewed":
                reviewed.append(entry)

    def collisions(index):
        return {key: tuple(ids) for key, ids in index.items() if len(ids) > 1}

    return Catalog(translation_id, tuple(reviewed), collisions(names), collisions(ranges))
