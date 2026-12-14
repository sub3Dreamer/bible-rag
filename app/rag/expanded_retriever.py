"""Bounded lexical query expansion for offline retrieval experiments."""
import re

from app.rag.concept_retriever import CONCEPTS
from app.rag.fusion import reciprocal_rank_fusion
from app.rag.hybrid_retriever import DEFAULT_CANDIDATE_K, DEFAULT_RRF_K


def expand(question: str) -> str:
    # Preserve explicit references and quoted strings verbatim.
    if re.search(r"""[\d"'“”‘’「」]""", question):
        return question
    additions = []
    for pattern in CONCEPTS.values():
        if not re.search(pattern, question):
            continue
        # Only emit literal alternatives, never regex syntax or generated references.
        for term in pattern.split("|"):
            if re.fullmatch(r"[가-힣]+(?: [가-힣]+)*", term) and term not in question:
                additions.append(term)
                break
        if len(additions) == 3:
            break
    return " ".join([question, *additions])


class ExpandedRetriever:
    def __init__(self, hybrid, *, combine):
        self.hybrid = hybrid
        self.combine = combine

    def search(self, question, translation_id="krv", k=5):
        if k <= 0:
            return []
        expanded = expand(question)
        if not self.combine or expanded == question:
            return self.hybrid.search(expanded, translation_id=translation_id, k=k)
        results = [
            self.hybrid.search(q, translation_id=translation_id, k=max(DEFAULT_CANDIDATE_K, k))
            for q in (question, expanded)
        ]
        return reciprocal_rank_fusion(results, k=k, rrf_k=DEFAULT_RRF_K)
