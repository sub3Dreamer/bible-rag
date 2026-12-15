"""Optional RAG graph with request-local, bounded retries."""
from json import JSONDecodeError
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from app.rag.context_expansion import format_context
from app.rag.generator import InvalidGeneration
from app.rag.hybrid_retriever import DEFAULT_TOP_K
from app.rag.query_router import QueryRouter, SearchPlan
from app.rag.recovery import eligible, recover
from app.rag.service import BibleRAG
from app.rag.sufficiency import Decision, assess


class Request(TypedDict):
    question: str
    translation_id: str
    k: int


class Result(TypedDict):
    response: dict


class State(Request, total=False):
    searched_again: bool
    regenerated: bool
    invalid_generation: bool
    plan: SearchPlan
    route: str
    decision: Decision
    chunks: list[dict]
    generation: dict
    response: dict


class BibleRAGGraph:
    def __init__(self, service: BibleRAG, *, routing: bool = False, check_evidence: bool = False,
                 recover_quotes: bool = False, retry: bool = False):
        self.service = service
        self.retry = retry
        self.recover_quotes = recover_quotes
        self.router = None
        if routing:
            lexical = service.retriever.bm25_retriever
            self.router = QueryRouter(service.retriever, lexical, lexical.chunks)
        graph = StateGraph(State, input_schema=Request, output_schema=Result)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("generate", self._generate)
        graph.add_node("verify", self._verify)
        if routing:
            graph.add_node("classify", self._classify)
            graph.add_edge(START, "classify")
            graph.add_edge("classify", "retrieve")
        else:
            graph.add_edge(START, "retrieve")
        if retry:
            graph.add_node("search_again", self._search_again)
            graph.add_conditional_edges("search_again", lambda state: bool(state["chunks"]),
                                        {True: "assess", False: END})
            graph.add_node("regenerate", self._regenerate)
            graph.add_edge("regenerate", "verify")
        if check_evidence or retry:
            graph.add_node("assess", self._assess)
            graph.add_conditional_edges("assess", self._after_assess,
                                        ["generate", END] + (["search_again"] if retry else []))
        graph.add_conditional_edges("retrieve", lambda state: bool(state["chunks"]),
                                    {True: "assess" if check_evidence or retry else "generate", False: END})
        graph.add_edge("generate", "verify")
        if recover_quotes:
            graph.add_node("recover", self._recover)
            graph.add_edge("recover", END)
        exits = [END] + (["recover"] if recover_quotes else []) + (["regenerate"] if retry else [])
        graph.add_conditional_edges("verify", self._after_verify, exits)
        self._graph = graph.compile()

    def _classify(self, state: State) -> dict:
        return {"plan": self.router.classify(state["question"], state["translation_id"], state["k"])}

    def _retrieve(self, state: State) -> dict:
        args = dict(question=state["question"], translation_id=state["translation_id"], k=state["k"])
        if self.router is None:
            route, chunks = "hybrid", self.service.retriever.search(**args)
        else:
            route, chunks = self.router.execute(state["plan"], **args)
        if not chunks:
            return {"route": route, "chunks": [], "response": self.service.answer_from_chunks(state["question"], [])}
        return {"route": route, "chunks": chunks}

    def _assess(self, state: State) -> dict:
        question, chunks = state["question"], state["chunks"]
        decision = assess(self.service.generator.llm, question, chunks)
        if decision == "sufficient":
            return {"decision": decision}
        return {"decision": decision, "response": self.service.abstain(question, chunks)}

    def _after_assess(self, state: State) -> str:
        if state["decision"] == "sufficient":
            return "generate"
        if self.retry and state["decision"] == "insufficient" and not state.get("searched_again"):
            return "search_again"
        return END

    def _search_again(self, state: State) -> dict:
        hybrid = self.service.retriever
        dense = state["route"] == "hybrid"
        engine = hybrid.dense_retriever if dense else hybrid
        chunks = engine.search(question=state["question"], translation_id=state["translation_id"], k=state["k"])
        previous = {c["chunk_id"] for c in state["chunks"]}
        if not any(c["chunk_id"] not in previous for c in chunks):
            # Keep the original abstention and its provenance.
            return {"searched_again": True, "chunks": []}
        return {"searched_again": True, "route": "dense" if dense else "hybrid", "chunks": chunks}

    def _generate(self, state: State) -> dict:
        try:
            generation = self.service.generate_answer(state["question"], state["chunks"])
        except (InvalidGeneration, JSONDecodeError):
            if not self.retry:
                raise
            return {"invalid_generation": True}
        return {"generation": generation, "invalid_generation": False}

    def _regenerate(self, state: State) -> dict:
        try:
            generation = self.service.generator.generate(
                question=state["question"], context=format_context(state["chunks"]), retry=True)
        except (InvalidGeneration, JSONDecodeError):
            return {"regenerated": True, "invalid_generation": True}
        return {"regenerated": True, "invalid_generation": False, "generation": generation}

    def _verify(self, state: State) -> Result:
        if state.get("invalid_generation"):
            return {"response": self.service.abstain(state["question"], state["chunks"])}
        return {"response": self.service.verified_response(
            state["question"], state["chunks"], state["generation"]
        )}

    def _after_verify(self, state: State) -> str:
        if state["response"]["sources"] or state.get("regenerated"):
            return END
        if not state.get("invalid_generation"):
            if not state["generation"]["source_ids"]:
                return END
            if self.recover_quotes and eligible(state["generation"], state["chunks"]):
                return "recover"
        return "regenerate" if self.retry else END

    def _recover(self, state: State) -> Result:
        _, _, response = recover(self.service, state["question"], state["chunks"], state["generation"])
        return {"response": response or state["response"]}

    def ask(self, question: str, translation_id: str = "krv", k: int = DEFAULT_TOP_K) -> dict:
        self.service.validate_request(question, k)
        with tracing_context(enabled=False, parent=False):
            result = self._graph.invoke(Request(question=question, translation_id=translation_id, k=k))
        return result["response"]
