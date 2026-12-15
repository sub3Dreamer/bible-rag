"""Rule-based routing for the KRV retrieval experiment."""
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from typing import Literal
import re
import sqlite3

from app.utils.bible_verse import DB_PATH

QUOTE = re.compile(r'"([^"\n]+)"|“([^”\n]+)”|‘([^’\n]+)’|「([^」\n]+)」|\'([^\'\n]+)\'')


def read_chunk(chunk):
    start, end = chunk["start_verse"], chunk["end_verse"]
    params = (chunk["translation_id"], chunk["book_id"], chunk["chapter"], start, end)
    with closing(sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True)) as conn:
        rows = conn.execute(
            "SELECT verse, text FROM verses WHERE translation_id=? AND book_id=? "
            "AND chapter=? AND verse BETWEEN ? AND ? ORDER BY verse", params,
        ).fetchall()
    if [number for number, _ in rows] != list(range(start, end+1)):
        return None
    return dict(chunk, text="\n".join(f"{n}. {text}" for n, text in rows))


def literal_spans(text):
    compact = re.sub(r"[^가-힣]", "", text)
    return {compact[i:i+8] for i in range(len(compact)-7)}


@dataclass(frozen=True)
class SearchPlan:
    strategy: Literal["sqlite", "lexical", "literal", "hybrid", "empty"]
    selected: tuple[dict, ...] = ()
    phrase: str = ""


class QueryRouter:
    def __init__(self, hybrid, lexical, chunks, *, lookup=read_chunk, detect_literal=False):
        self.hybrid = hybrid
        self.lexical = lexical
        self.lookup = lookup
        self.detect_literal = detect_literal
        self.chapters = defaultdict(list)
        names = set()
        for chunk in chunks:
            name = chunk["book_name"]
            names.add(name)
            key = (chunk["translation_id"], name, chunk["chapter"])
            self.chapters[key].append(chunk)
        books = "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
        self.reference = re.compile(
            rf"(?<![가-힣])({books})\s*(\d{{1,3}})\s*(?:장|편|:)\s*(\d{{1,3}})(?!\d)"
            r"\s*절?(?:\s*[-~–]\s*(\d{1,3})(?!\d)\s*절?)?"
        )

    def search(self, question, translation_id="krv", k=5):
        return self.routed_search(question, translation_id, k)[1]

    def routed_search(self, question, translation_id="krv", k=5):
        plan = self.classify(question, translation_id, k)
        return self.execute(plan, question, translation_id, k)

    def classify(self, question, translation_id="krv", k=5) -> SearchPlan:
        if k < 1:
            return SearchPlan("empty")
        refs = list(self.reference.finditer(question))
        quotes = list(QUOTE.finditer(question))
        if len(refs) == 1 and not re.search(r"비교|부터|까지|[,，]|(?:장|편|:)\s*\d+\s*절?\s*[-~–]\s*\d+\s*:", question):
            book, chapter, first, last = refs[0].groups()
            start, end = int(first), int(last or first)
            chapter_chunks = self.chapters.get((translation_id, book, int(chapter)), [])
            selected = sorted(
                (c for c in chapter_chunks if c["start_verse"] <= end and c["end_verse"] >= start),
                key=lambda c: c["start_verse"],
            )
            if (0 < start <= end and 0 < len(selected) <= k
                    and selected[0]["start_verse"] <= start and selected[-1]["end_verse"] >= end
                    and all(a["end_verse"] + 1 == b["start_verse"] for a, b in zip(selected, selected[1:]))):
                return SearchPlan("sqlite", selected=tuple(selected))
        if not refs and len(quotes) == 1:
            phrase = next(t for t in quotes[0].groups() if t is not None).strip()
            if len(re.sub(r"\s", "", phrase)) >= 4:
                return SearchPlan("lexical", phrase=phrase)
        if self.detect_literal and not refs and not quotes and literal_spans(question):
            return SearchPlan("literal", phrase=question)
        return SearchPlan("hybrid")

    def execute(self, plan: SearchPlan, question, translation_id="krv", k=5):
        if plan.strategy == "empty":
            return "empty", []
        if plan.strategy == "sqlite":
            results = [self.lookup(c) for c in plan.selected]
            if results and all(results):
                return "sqlite", results
        elif plan.strategy in ("lexical", "literal"):
            results = self.lexical.search(plan.phrase, translation_id=translation_id, k=k)
            if results and (plan.strategy == "lexical" or
                            literal_spans(question).intersection(literal_spans(results[0]["text"]))):
                return "lexical", results
        return "hybrid", self.hybrid.search(question, translation_id=translation_id, k=k)
