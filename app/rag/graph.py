"""Optional single-pass RAG graph with request-local state."""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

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
    plan: SearchPlan
    route: str
    decision: Decision
    chunks: list[dict]
    generation: dict
    response: dict


class BibleRAGGraph:
    def __init__(self, service: BibleRAG, *, routing: bool = False, check_evidence: bool = False,
                 recover_quotes: bool = False):
        self.service = service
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
        if check_evidence:
            graph.add_node("assess", self._assess)
            graph.add_conditional_edges("assess", lambda state: state["decision"] == "sufficient",
                                        {True: "generate", False: END})
        graph.add_conditional_edges("retrieve", lambda state: bool(state["chunks"]),
                                    {True: "assess" if check_evidence else "generate", False: END})
        graph.add_edge("generate", "verify")
        if recover_quotes:
            graph.add_node("recover", self._recover)
            graph.add_conditional_edges("verify", self._needs_recovery, {True: "recover", False: END})
            graph.add_edge("recover", END)
        else:
            graph.add_edge("verify", END)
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

    def _generate(self, state: State) -> dict:
        return {"generation": self.service.generate_answer(state["question"], state["chunks"])}

    def _verify(self, state: State) -> Result:
        return {"response": self.service.verified_response(
            state["question"], state["chunks"], state["generation"]
        )}

    @staticmethod
    def _needs_recovery(state: State) -> bool:
        return not state["response"]["sources"] and eligible(state["generation"], state["chunks"])

    def _recover(self, state: State) -> Result:
        _, _, response = recover(self.service, state["question"], state["chunks"], state["generation"])
        return {"response": response or state["response"]}

    def ask(self, question: str, translation_id: str = "krv", k: int = DEFAULT_TOP_K) -> dict:
        self.service.validate_request(question, k)
        with tracing_context(enabled=False, parent=False):
            result = self._graph.invoke(Request(question=question, translation_id=translation_id, k=k))
        return result["response"]
