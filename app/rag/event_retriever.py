"""Opt-in metadata ranking. Only a unique, complete name may bypass fallback."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from app.rag.domain_metadata import Catalog, PassageRange, name_key


@dataclass(frozen=True)
class EventHit:
    event_id: str
    ranges: tuple[PassageRange, ...]


class EventRetriever:
    def __init__(self, catalog: Catalog, embeddings, tokenizer):
        entries = catalog.reviewed
        if not entries or any(e.review_status != "reviewed" for e in entries):
            raise ValueError("Expected reviewed entries")
        self.hits = [EventHit(e.event_id, e.passage_ranges) for e in entries]
        self.names = defaultdict(list)
        self.ambiguous = set(catalog.ambiguous_names)
        documents = []
        for i, e in enumerate(entries):
            for label in (e.title, *e.aliases):
                self.names[name_key(label)].append(i)
            documents.append(" ".join((e.title, *e.aliases, *e.topics, e.summary)))
        self.tokenizer = tokenizer
        self.lexical = BM25Okapi([tokenizer(d) for d in documents])
        self.embeddings = embeddings
        self.matrix = np.asarray(embeddings.embed_documents(documents), dtype=np.float32)

    def search(self, question, method="name", k=5):
        query = name_key(question)
        if not query or k <= 0:
            return []
        if method == "name":
            ids = self.names.get(query, ())
            if len(ids) != 1 or query in self.ambiguous:
                return []
            return [self.hits[ids[0]]]
        if method == "bm25":
            scores = self.lexical.get_scores(self.tokenizer(query))
        elif method == "dense":
            # LocalE5Embeddings normalizes both sides.
            scores = self.matrix @ np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        else:
            raise ValueError("Unknown event retrieval method")
        return [self.hits[i] for i in np.argsort(-scores, kind="stable")
                if np.isfinite(scores[i]) and scores[i] > 0][:k]

    def route(self, question, fallback):
        hits = self.search(question)
        return hits if hits else fallback(question)
