"""Experimental KRV event routes. Only source chunks leave this module."""
from collections import defaultdict

from app.rag.fusion import reciprocal_rank_fusion
from app.rag.domain_metadata import name_key


class EventChunks:
    def __init__(self, events, chunks, entries):
        self.events = events
        self.labels = {e.event_id: (e.title, *e.aliases) for e in entries if e.review_status == "reviewed"}
        if any(hit.event_id not in self.labels for hit in events.hits):
            raise ValueError("Missing reviewed metadata")
        self.by_id = self.index_ranges(events.hits, chunks)

    @staticmethod
    def index_ranges(hits, chunks):
        chapters = defaultdict(list)
        for row in chunks:
            if row["translation_id"] == "krv":
                chapters[row["book_id"], row["chapter"]].append(row)
        for rows in chapters.values():
            rows.sort(key=lambda c: c["start_verse"])
        by_id = {}
        for hit in hits:
            selected = {}
            for span in hit.ranges:
                cursor = span.start_verse
                for row in chapters[span.book_id, span.chapter]:
                    if row["end_verse"] < span.start_verse or row["start_verse"] > span.end_verse:
                        continue
                    if max(span.start_verse, row["start_verse"]) != cursor:
                        raise ValueError("Gap or overlap in source chunks")
                    cursor = min(span.end_verse, row["end_verse"]) + 1
                    selected.setdefault(row["chunk_id"], row)
                if cursor != span.end_verse + 1:
                    raise ValueError("Incomplete source range")
            by_id[hit.event_id] = tuple(selected.values())
        return by_id

    def match(self, question):
        hits = self.events.select(question, "phrasing")
        return hits[0].event_id if len(hits) == 1 else None

    def alternative(self, key, question):
        query = name_key(question)
        for label in self.labels[key]:
            if name_key(label) not in query and self.match(label) == key:
                return label
        return None


class EventHybrid:
    def __init__(self, hybrid, mapping, mode):
        if mode not in ("route", "rrf", "weighted", "expand"):
            raise ValueError("Unsupported event strategy")
        self.hybrid = hybrid
        self.mapping = mapping
        self.mode = mode

    def search(self, question, translation_id="krv", k=5):
        if k <= 0:
            return []
        key = self.mapping.match(question) if translation_id == "krv" else None
        if key is None:
            return self.hybrid.search(question, translation_id=translation_id, k=k)
        rows = self.mapping.by_id[key]
        if self.mode == "route":
            return [dict(row) for row in rows[:k]]
        depth = max(k, self.hybrid.candidate_k)
        if self.mode == "expand":
            alternative = self.mapping.alternative(key, question)
            if not alternative:
                return self.hybrid.search(question, translation_id=translation_id, k=k)
            ranked = [self.hybrid.search(q, translation_id=translation_id, k=depth)
                      for q in (question, alternative)]
            return reciprocal_rank_fusion(ranked, k=k, rrf_k=self.hybrid.rrf_k)
        args = dict(question=question, translation_id=translation_id, k=depth)
        dense = self.hybrid.dense_retriever.search(**args)
        lexical = self.hybrid.bm25_retriever.search(**args)
        weight = 1.5 if self.mode == "weighted" else 1.0
        return reciprocal_rank_fusion([dense, lexical, list(rows[:depth])], k=k,
                                      rrf_k=self.hybrid.rrf_k, weights=(1.0, 1.0, weight))
