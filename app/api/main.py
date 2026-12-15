"""Run from the project root with python -m app.api.main."""
from contextlib import asynccontextmanager
from json import JSONDecodeError
import os

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from httpx import RequestError
from langsmith import tracing_context
from ollama import ResponseError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.api.schemas import Answer, Error, Query, SearchResult
from app.rag.generator import InvalidGeneration


def local_service():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", ANONYMIZED_TELEMETRY="False",
                      LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false",
                      LANGCHAIN_TRACING="false", NO_PROXY="127.0.0.1,localhost",
                      no_proxy="127.0.0.1,localhost")
    from app.rag.service import BibleRAG
    return BibleRAG()


def create_app(factory=local_service):
    @asynccontextmanager
    async def lifespan(api):
        try:
            api.state.service = factory()
        except Exception:
            raise RuntimeError("RAG initialization failed") from None
        try:
            yield
        finally:
            del api.state.service

    api = FastAPI(title="Bible RAG", lifespan=lifespan, docs_url=None, redoc_url=None,
                  responses={status: {"model": Error} for status in (422, 500, 502, 503)})
    api.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @api.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        return JSONResponse({"code": "invalid_request"}, status_code=422)

    @api.middleware("http")
    async def protect_response(request, call_next):
        try:
            with tracing_context(enabled=False, parent=False):
                response = await call_next(request)
        except (InvalidGeneration, JSONDecodeError):
            response = JSONResponse({"code": "invalid_generation"}, status_code=502)
        except (ConnectionError, TimeoutError, RequestError, ResponseError):
            response = JSONResponse({"code": "backend_unavailable"}, status_code=503)
        except Exception:
            response = JSONResponse({"code": "internal_error"}, status_code=500)
        response.headers["Cache-Control"] = "no-store"
        return response

    @api.post("/v1/search")
    def search(query: Query, request: Request) -> SearchResult:
        chunks = request.app.state.service.retriever.search(**query.model_dump())
        return SearchResult(results=chunks)

    @api.post("/v1/ask")
    def ask(query: Query, request: Request) -> Answer:
        result = request.app.state.service.ask(**query.model_dump())
        chunks = {c["chunk_id"]: c for c in result["retrieved_chunks"]}
        if not result["sources"]:
            return Answer(status="abstained" if chunks else "no_results",
                          answer=result["answer"], sources=[])
        cited = [chunks[s["chunk_id"]] for s in result["sources"]]
        return Answer(status="answered", answer=result["answer"], sources=cited)

    return api


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, access_log=False, proxy_headers=False)
