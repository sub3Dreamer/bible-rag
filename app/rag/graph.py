"""Optional single-pass RAG graph with request-local state."""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from app.rag.hybrid_retriever import DEFAULT_TOP_K
from app.rag.service import BibleRAG


class Request(TypedDict):
    question: str
    translation_id: str
    k: int


class Result(TypedDict):
    response: dict


class State(Request, total=False):
    chunks: list[dict]
    generation: dict
    response: dict


class BibleRAGGraph:
    def __init__(self, service: BibleRAG):
        self.service = service
        graph = StateGraph(State, input_schema=Request, output_schema=Result)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("generate", self._generate)
        graph.add_node("verify", self._verify)
        graph.add_edge(START, "retrieve")
        graph.add_conditional_edges("retrieve", lambda state: bool(state["chunks"]),
                                    {True: "generate", False: END})
        graph.add_edge("generate", "verify")
        graph.add_edge("verify", END)
        self._graph = graph.compile()

    def _retrieve(self, state: State) -> dict:
        chunks = self.service.retriever.search(
            question=state["question"], translation_id=state["translation_id"], k=state["k"]
        )
        if not chunks:
            return {"chunks": [], "response": self.service.answer_from_chunks(state["question"], [])}
        return {"chunks": chunks}

    def _generate(self, state: State) -> dict:
        return {"generation": self.service.generate_answer(state["question"], state["chunks"])}

    def _verify(self, state: State) -> Result:
        return {"response": self.service.verified_response(
            state["question"], state["chunks"], state["generation"]
        )}

    def ask(self, question: str, translation_id: str = "krv", k: int = DEFAULT_TOP_K) -> dict:
        self.service.validate_request(question, k)
        with tracing_context(enabled=False, parent=False):
            result = self._graph.invoke(Request(question=question, translation_id=translation_id, k=k))
        return result["response"]
