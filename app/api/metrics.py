"""Process-local aggregates with fixed dimensions and no request content."""
from collections import Counter
from time import perf_counter


class Metrics:
    def __init__(self):
        self.requests = Counter()
        self.elapsed_ms = Counter()
        self.cache = Counter()
        self.active = 0

    def snapshot(self):
        return dict(active=self.active, cache=dict(self.cache), requests=[
            dict(path=path, status=status, outcome=outcome, count=count,
                 mean_ms=round(self.elapsed_ms[key] / count, 2))
            for key, count in self.requests.items()
            for path, status, outcome in [key]
        ])


class ObserveRequests:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get("path")
        if scope["type"] != "http" or path not in (
            "/v1/search", "/v1/ask", "/v1/ask/stream", "/v1/compare", "/v1/experiment/ask"
        ):
            return await self.app(scope, receive, send)
        metrics = scope["app"].state.metrics
        start = perf_counter()
        metrics.active += 1
        status = 0
        completed = False

        async def observe(message):
            nonlocal status, completed
            await send(message)
            if message["type"] == "http.response.start":
                status = message["status"]
            if message["type"] == "http.response.body" and not message.get("more_body"):
                completed = True

        try:
            await self.app(scope, receive, observe)
        finally:
            metrics.active -= 1
            outcome = scope.get("state", {}).get("outcome", "http") if completed else "interrupted"
            key = path, status, outcome
            metrics.requests[key] += 1
            metrics.elapsed_ms[key] += (perf_counter() - start) * 1000
