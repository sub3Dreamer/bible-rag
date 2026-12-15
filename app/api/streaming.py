"""SSE protocol for the local, verified answer pipeline."""
from json import JSONDecodeError
import json

from httpx import RequestError
from ollama import ResponseError
from app.api.runtime import BackendBusy, RequestExpired
from app.api.schemas import Answer, Query
from app.rag.generator import InvalidGeneration


def public_answer(result: dict) -> Answer:
    chunks = {c["chunk_id"]: c for c in result["retrieved_chunks"]}
    if not result["sources"]:
        return Answer(status="abstained" if chunks else "no_results",
                      answer=result["answer"], sources=[])
    cited = [chunks[s["chunk_id"]] for s in result["sources"]]
    return Answer(status="answered", answer=result["answer"], sources=cited)


def error_info(exc: Exception) -> tuple[int, str]:
    if isinstance(exc, BackendBusy):
        return 503, "backend_busy"
    if isinstance(exc, RequestExpired):
        return 504, "request_timeout"
    if isinstance(exc, (InvalidGeneration, JSONDecodeError)):
        return 502, "invalid_generation"
    if isinstance(exc, (ConnectionError, TimeoutError, RequestError, ResponseError)):
        return 503, "backend_unavailable"
    return 500, "internal_error"


def event(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def answer_events(service, query: Query, runtime, state=None):
    deadline = runtime.deadline()
    try:
        yield event("progress", {"stage": "searching"})
        chunks = await runtime.search(service, query, deadline)
        if chunks:
            yield event("progress", {"stage": "generating"})
            draft = await runtime.run(deadline, service.generate_answer, query.question, chunks)
            yield event("progress", {"stage": "verifying"})
            result = await runtime.run(deadline, service.verified_response, query.question, chunks, draft)
        else:
            result = service.answer_from_chunks(query.question, [])
        answer = public_answer(result)
        final = event("result", answer.model_dump())
        outcome = answer.status
    except Exception as exc:
        _, code = error_info(exc)
        final = event("error", {"code": code})
        outcome = code
    if state is not None:
        state.outcome = outcome
    yield final
