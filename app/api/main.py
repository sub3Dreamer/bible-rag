"""Run from the project root with python -m app.api.main."""
from contextlib import asynccontextmanager
import os

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from langsmith import tracing_context
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.api.schemas import Answer, Error, Query, SearchResult
from app.api.streaming import answer_events, error_info, public_answer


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
        except Exception as exc:
            status, code = error_info(exc)
            response = JSONResponse({"code": code}, status_code=status)
        response.headers["Cache-Control"] = "no-store"
        return response

    @api.post("/v1/search")
    def search(query: Query, request: Request) -> SearchResult:
        chunks = request.app.state.service.retriever.search(**query.model_dump())
        return SearchResult(results=chunks)

    @api.post("/v1/ask")
    def ask(query: Query, request: Request) -> Answer:
        return public_answer(request.app.state.service.ask(**query.model_dump()))

    @api.post("/v1/ask/stream", response_class=StreamingResponse,
              responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}})
    async def stream(query: Query, request: Request):
        return StreamingResponse(answer_events(request.app.state.service, query),
                                 media_type="text/event-stream",
                                 headers={"X-Accel-Buffering": "no"})

    return api


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, access_log=False, proxy_headers=False)
