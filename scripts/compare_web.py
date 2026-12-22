"""Local, opt-in search comparison. The standard API never imports this module."""
from collections import defaultdict
from functools import partial
from http.client import HTTPException
from typing import Literal

from fastapi import Request
from pydantic import BaseModel

from app.api.main import create_app, local_service
from app.api.schemas import Answer, Passage, Query
from app.api.streaming import public_answer
from app.rag.event_hybrid import EventChunks, EventHybrid
from app.rag.event_context import restore_event
from app.rag.domain_metadata import name_key
from app.rag.event_retriever import EventHit, REQUEST_END
from app.rag.query_expansion import expand, prioritize, resolve
from app.rag.local_ollama import local_api
from app.rag.model_config import DEFAULT_MODEL


class ComparisonQuery(Query):
    strategy: Literal["route", "weighted", "rrf", "expand", "reference", "auto"]
    include_drafts: bool = True
    event_context: bool = False


class RestoredPassage(Passage):
    source_chunk_ids: list[str]


class Selection(BaseModel):
    auto_route: Literal["weighted", "reference", "hybrid"] | None = None
    hint_status: Literal["applied", "missing", "invalid", "unavailable"] | None = None
    hint_label: str | None = None
    matched: bool
    draft_match: bool
    catalog_size: int
    applied: bool
    context_status: Literal["original", "restored", "over_budget", "incomplete", "no_anchor"] = "original"
    restored: list[RestoredPassage] = []
    context_tokens: int = 0


class Comparison(Selection):
    baseline: list[Passage]
    experiment: list[Passage]


class ExperimentAnswer(Selection):
    verified: Answer
    retrieved: list[Passage]
    reason: Literal["no_citations", "citation_rejected"] | None = None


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
        self.ranges = {e.event_id: e.passage_ranges for e in entries}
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


def current_mappings(review, chunks, notes, previous):
    from app.rag.domain_metadata import validate_catalog
    from scripts.domain_review import digest, passage
    from scripts.domain_review_notes import LEVELS

    review.check_source()
    if notes.keys() != review.items.keys():
        raise ValueError("Unknown source or review report")
    for old in previous:
        current = review.items[old.event_id]
        if current.version < old.version or (current.version == old.version and current != old):
            raise ValueError("Missing review history")
    catalog = validate_catalog(review.items.values(), review.database)
    for item in catalog.reviewed:
        if digest(passage(item, review.database)) != review.proofs.get(item.event_id):
            raise ValueError("Passage changed")
    # Preserve the original tentative group until a new human decision replaces it.
    original = {e.event_id: e.version for e in previous}
    drafts = tuple(e for k, e in review.items.items()
                   if notes[k].level == LEVELS[2] and e.review_status != "rejected"
                   and e.version == original.get(k, 1))
    tentative = {e.event_id for e in drafts}
    approved = tuple(e for e in catalog.reviewed if e.event_id not in tentative)
    return {flag: ComparisonIndex(approved, drafts if flag else (), chunks, catalog.ambiguous_names)
            for flag in (False, True)}


def build_mapping(hybrid):
    from hashlib import sha256
    from scripts.benchmark_events import EXPORT, FINGERPRINT, Review, load_entries, load_notes

    review = Review()
    raw = EXPORT.read_bytes()
    if sha256(raw).hexdigest() != FINGERPRINT:
        raise ValueError("Original export changed")
    return current_mappings(review, hybrid.bm25_retriever.chunks, load_notes(review.key), load_entries(raw))


def reference_search(hybrid, query, baseline):
    chunks = hybrid.bm25_retriever.chunks
    books = sorted({c["book_id"] for c in chunks if c["translation_id"] == "krv"})
    selection = Selection(matched=False, draft_match=False, catalog_size=0, applied=False)
    try:
        _, ref, valid = expand(query.question, books, True, local_api=partial(local_api, timeout=15))
    except (OSError, HTTPException, RuntimeError, ValueError):
        selection.hint_status = "unavailable"
    else:
        matches, span = resolve(chunks, ref)
        if span:
            selection.applied = True
            selection.hint_status = "applied"
            selection.hint_label = (f"{matches[0]['book_name']} {span['chapter']}:"
                                    f"{span['start_verse']}–{span['end_verse']}")
            ranked = prioritize(matches, baseline)[:query.k]
            return ranked, ranked, selection
        selection.hint_status = "missing" if valid and ref is None else "invalid"
    return baseline, baseline, selection


def select_chunks(hybrid, mappings, query, baseline=None):
    auto = query.strategy == "auto"
    mapping = None if query.strategy == "reference" else mappings[query.include_drafts]
    key = mapping.match(query.question) if mapping is not None else None
    if mapping is None or (auto and key is None):
        if baseline is None:
            baseline = hybrid.search(query.question, translation_id=query.translation_id, k=query.k)
        ranked, context, selection = reference_search(hybrid, query, baseline)
        if auto:
            selection.auto_route = "reference" if selection.applied else "hybrid"
            selection.catalog_size = len(mapping.labels)
        return ranked, context, selection
    args = query.model_dump(include={"question", "translation_id", "k"})
    applied = key is not None and (query.strategy != "expand" or
                                   mapping.alternative(key, query.question) is not None)
    if applied:
        chunks = EventHybrid(hybrid, mapping, "weighted" if auto else query.strategy).search(**args)
    else:
        chunks = hybrid.search(**args) if baseline is None else baseline
    selection = Selection(matched=key is not None, draft_match=key in mapping.drafts,
                          catalog_size=len(mapping.labels), applied=applied)
    context = chunks
    if auto:
        selection.auto_route = "weighted"
    if applied and (query.event_context or (auto and "event_context" not in query.model_fields_set)):
        tokenizer = hybrid.dense_retriever.embeddings.model.tokenizer
        restored = restore_event(chunks, mapping.by_id[key], mapping.ranges[key],
                                 lambda t: len(tokenizer.encode(t, add_special_tokens=False, truncation=False)))
        context = restored.passages
        selection.context_status = restored.status
        selection.context_tokens = restored.tokens
        selection.restored = [RestoredPassage(**p) for p in context]
    return chunks, context, selection


def compare(hybrid, mappings, query):
    baseline = hybrid.search(question=query.question, translation_id=query.translation_id, k=query.k)
    chunks, _, selection = select_chunks(hybrid, mappings, query, baseline)
    return Comparison(baseline=baseline, experiment=chunks, **selection.model_dump())


def generate_experiment(service, mappings, query):
    retrieved, chunks, selection = select_chunks(service.retriever, mappings, query)
    reason = None
    if chunks:
        draft = service.generate_answer(query.question, chunks)
        verified = public_answer(service.verified_response(query.question, chunks, draft))
        if verified.status == "abstained":
            reason = "citation_rejected" if draft["source_ids"] else "no_citations"
    elif selection.context_status != "original":
        verified = Answer(status="abstained", answer="사건 본문 전체를 사용할 수 없어 답변을 보류했습니다.", sources=[])
    else:
        verified = public_answer(service.answer_from_chunks(query.question, []))
    return ExperimentAnswer(verified=verified, retrieved=retrieved, reason=reason, **selection.model_dump())


COMPARISON_MODEL = DEFAULT_MODEL


def create_comparison_app(factory=None, mapping_factory=build_mapping, *, model_name=COMPARISON_MODEL):
    def setup():
        service = local_service(model_name=model_name) if factory is None else factory()
        api.state.mapping = mapping_factory(service.retriever)
        return service

    api = create_app(setup, comparison=True)

    @api.post("/v1/compare")
    async def compare_search(query: ComparisonQuery, request: Request) -> Comparison:
        state = request.app.state
        return await state.runtime.run(state.runtime.deadline(), compare,
                                       state.service.retriever, state.mapping, query)

    @api.post("/v1/experiment/ask")
    async def experiment_answer(query: ComparisonQuery, request: Request) -> ExperimentAnswer:
        state = request.app.state
        result = await state.runtime.run(state.runtime.deadline(), generate_experiment,
                                         state.service, state.mapping, query)
        request.state.outcome = result.verified.status
        return result

    return api


if __name__ == "__main__":
    import argparse
    import uvicorn
    from app.rag.generator import QWEN3_MODELS
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("qwen2.5:3b", "qwen2.5:7b") + QWEN3_MODELS,
                        default=COMPARISON_MODEL)
    uvicorn.run(create_comparison_app(model_name=parser.parse_args().model), host="127.0.0.1", port=8012,
                access_log=False, proxy_headers=False)
