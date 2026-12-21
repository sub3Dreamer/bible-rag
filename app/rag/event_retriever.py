"""Opt-in metadata ranking. Only a unique, complete name may bypass fallback."""
from collections import defaultdict
from dataclasses import dataclass
import re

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
        scores = self._scores(query, method)
        return [self.hits[i] for i in np.argsort(-scores, kind="stable")
                if np.isfinite(scores[i]) and scores[i] > 0][:k]

    def _scores(self, query, method):
        if method == "bm25":
            return self.lexical.get_scores(self.tokenizer(query))
        if method == "dense":
            # LocalE5Embeddings normalizes both sides.
            return self.matrix @ np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        raise ValueError("Unknown event retrieval method")

    def route(self, question, fallback, *, policy="name"):
        hits = self.search(question) if policy == "name" else self.select(question, policy)
        return hits if hits else fallback(question)

    def select(self, question, policy):
        """Experimental single-event routing. An empty result requires fallback."""
        if policy not in ("phrasing", "agreement", "margin"):
            raise ValueError("Unknown routing policy")
        query = name_key(question)
        if not query or query in self.ambiguous or query in self.names:
            return self.search(query)
        label = REQUEST_END.sub("", query).strip()
        if label in self.ambiguous or label in self.names:
            return self.search(label)
        if policy == "phrasing" or len(label.split()) < 2 or MULTIPLE.search(query):
            return []
        a = winner(self._scores(query, "bm25"), MIN_LEXICAL_GAP if policy == "margin" else 0,
                   relative=True)
        if a is None:
            return []
        b = winner(self._scores(query, "dense"), MIN_DENSE_GAP if policy == "margin" else 0)
        return [self.hits[a]] if a == b else []


REQUEST_END = re.compile(r"(?:에\s*대해(?:서)?|을|를)?\s*(?:알려|설명해)\s*(?:줘|주세요)[?.!]*$")
MULTIPLE = re.compile(r"비교|차이|그리고|\s및\s|[,;/]|(?:와|과|랑)\s")
# Fixed exploratory margins, not probabilities or production thresholds.
MIN_LEXICAL_GAP = 0.30
MIN_DENSE_GAP = 0.03


def winner(scores, minimum, *, relative=False):
    if len(scores) < 2 or not np.isfinite(scores).all():
        return None
    first, second = np.argsort(-scores, kind="stable")[:2]
    best, runner = float(scores[first]), float(scores[second])
    if best <= 0 or best <= runner:
        return None
    gap = (best - runner) / best if relative else best - runner
    return int(first) if gap >= minimum else None
