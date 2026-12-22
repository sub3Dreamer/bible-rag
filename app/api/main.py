"""Run from the project root with python -m app.api.main."""
from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langsmith import tracing_context
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.api.schemas import Answer, Error, Query, SearchResult
from app.api.runtime import LocalRuntime
from app.api.metrics import Metrics, ObserveRequests
from app.api.streaming import answer_events, error_info, public_answer


def local_service(*, model_name: str | None = None):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", ANONYMIZED_TELEMETRY="False",
                      LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false",
                      LANGCHAIN_TRACING="false", NO_PROXY="127.0.0.1,localhost",
                      no_proxy="127.0.0.1,localhost")
    from app.rag.generator import BibleGenerator
    from app.rag.service import BibleRAG
    options = {} if model_name is None else {"model_name": model_name}
    return BibleRAG(generator=BibleGenerator(http_timeout=30.0, **options))


def create_app(factory=local_service, *, runtime_factory=LocalRuntime, comparison=False):
    @asynccontextmanager
    async def lifespan(api):
        try:
            api.state.service = factory()
        except Exception:
            raise RuntimeError("RAG initialization failed") from None
        api.state.runtime = runtime_factory()
        api.state.metrics = Metrics()
        api.state.runtime.cache_counts = api.state.metrics.cache
        try:
            yield
        finally:
            api.state.runtime.close()
            del api.state.runtime
            del api.state.service

    api = FastAPI(title="Bible RAG", lifespan=lifespan, docs_url=None, redoc_url=None,
                  responses={status: {"model": Error} for status in (422, 500, 502, 503, 504)})
    api.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @api.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        return JSONResponse({"code": "invalid_request"}, status_code=422)

    @api.middleware("http")
    async def protect_response(request, call_next):
        origins = request.headers.getlist("origin")
        expected = f"{request.scope['scheme']}://{request.headers.get('host', '')}"
        if origins and origins != [expected]:
            response = JSONResponse({"code": "forbidden_origin"}, status_code=403)
        else:
            try:
                with tracing_context(enabled=False, parent=False):
                    response = await call_next(request)
            except Exception as exc:
                status, code = error_info(exc)
                request.state.outcome = code
                response = JSONResponse({"code": code}, status_code=status)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        return response

    api.add_middleware(ObserveRequests)

    web = Path(__file__).resolve().parents[1] / "web"
    api.mount("/assets", StaticFiles(directory=web / "assets"), name="assets")

    @api.get("/", include_in_schema=False)
    async def home():
        headers = {
            "Content-Security-Policy": "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
            "Referrer-Policy": "no-referrer",
        }
        if comparison:
            page = (web / "index.html").read_text(encoding="utf8")
            return HTMLResponse(page.replace("<!-- comparison -->",
                                (web / "comparison.html").read_text(encoding="utf8")), headers=headers)
        return FileResponse(web / "index.html", headers=headers)

    @api.get("/v1/metrics")
    async def metrics(request: Request):
        return request.app.state.metrics.snapshot()

    @api.post("/v1/search")
    async def search(query: Query, request: Request) -> SearchResult:
        state = request.app.state
        chunks = await state.runtime.search(state.service, query, state.runtime.deadline())
        return SearchResult(results=chunks)

    @api.post("/v1/ask")
    async def ask(query: Query, request: Request) -> Answer:
        state = request.app.state
        result = await state.runtime.run(state.runtime.deadline(), state.service.ask, **query.model_dump())
        answer = public_answer(result)
        request.state.outcome = answer.status
        return answer

    @api.post("/v1/ask/stream", response_class=StreamingResponse,
              responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}})
    async def stream(query: Query, request: Request):
        state = request.app.state
        return StreamingResponse(answer_events(state.service, query, state.runtime, request.state),
                                 media_type="text/event-stream",
                                 headers={"X-Accel-Buffering": "no"})

    return api


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, access_log=False, proxy_headers=False)
