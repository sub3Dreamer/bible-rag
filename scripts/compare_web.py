"""Local, opt-in search comparison. The standard API never imports this module."""
from collections import defaultdict
from typing import Literal

from fastapi import Request
from pydantic import BaseModel

from app.api.main import create_app, local_service
from app.api.schemas import Passage, Query
from app.rag.event_hybrid import EventChunks, EventHybrid
from app.rag.domain_metadata import name_key
from app.rag.event_retriever import EventHit, REQUEST_END


class ComparisonQuery(Query):
    strategy: Literal["route", "weighted", "rrf", "expand"]
    include_drafts: bool = False


class Comparison(BaseModel):
    baseline: list[Passage]
    experiment: list[Passage]
    matched: bool
    draft_match: bool
    catalog_size: int
    applied: bool


class ComparisonIndex:
    """Name-only experimental index. Never mutate or promote draft records."""
    def __init__(self, approved, drafts, chunks, ambiguous=()):
        self.drafts = {e.event_id for e in drafts}
        entries = (*approved, *drafts)
        if (any(e.review_status != "reviewed" for e in approved)
                or any(e.review_status == "rejected" for e in drafts)
                or len({e.event_id for e in entries}) != len(entries)):
            raise ValueError("Invalid comparison cohort")
        self.labels = {e.event_id: (e.title, *e.aliases) for e in entries}
        self.names = defaultdict(set)
        self.ambiguous = set(ambiguous)
        for e in entries:
            for label in self.labels[e.event_id]:
                key = name_key(label)
                self.names[key].add(e.event_id)
                if e.event_type == "parable" and key.endswith("의 비유"):
                    self.names[key.removesuffix("의 비유") + " 비유"].add(e.event_id)
        self.by_id = EventChunks.index_ranges(
            [EventHit(e.event_id, e.passage_ranges) for e in entries], chunks)

    def match(self, question):
        query = name_key(question)
        if query not in self.names and query not in self.ambiguous:
            query = REQUEST_END.sub("", query).strip()
        ids = self.names.get(query, ())
        return next(iter(ids)) if len(ids) == 1 and query not in self.ambiguous else None

    def alternative(self, key, question):
        return EventChunks.alternative(self, key, question)


def build_mapping(hybrid):
    from scripts.benchmark_events import EXPORT, Review, cohort, load_notes, LEVELS

    review = Review()
    notes = load_notes(review.key)
    catalog, _ = cohort(review, EXPORT.read_bytes(), notes)
    drafts = tuple(e for k, e in review.items.items() if notes[k].level == LEVELS[2])
    if len(catalog.reviewed) != 16 or len(drafts) != 61:
        raise ValueError("Unexpected comparison cohort")
    return {flag: ComparisonIndex(catalog.reviewed, drafts if flag else (),
                                  hybrid.bm25_retriever.chunks, catalog.ambiguous_names)
            for flag in (False, True)}


def compare(hybrid, mappings, query):
    mapping = mappings[query.include_drafts]
    args = query.model_dump(exclude={"strategy", "include_drafts"})
    baseline = hybrid.search(**args)
    key = mapping.match(query.question)
    applied = key is not None and (query.strategy != "expand" or
                                   mapping.alternative(key, query.question) is not None)
    experiment = EventHybrid(hybrid, mapping, query.strategy).search(**args) if applied else baseline
    return Comparison(baseline=baseline, experiment=experiment, matched=key is not None,
                      draft_match=key in mapping.drafts, catalog_size=len(mapping.labels), applied=applied)


def create_comparison_app(factory=local_service, mapping_factory=build_mapping):
    def setup():
        service = factory()
        api.state.mapping = mapping_factory(service.retriever)
        return service

    api = create_app(setup, comparison=True)

    @api.post("/v1/compare")
    async def compare_search(query: ComparisonQuery, request: Request) -> Comparison:
        state = request.app.state
        return await state.runtime.run(state.runtime.deadline(), compare,
                                       state.service.retriever, state.mapping, query)

    return api


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(create_comparison_app(), host="127.0.0.1", port=8012,
                access_log=False, proxy_headers=False)
