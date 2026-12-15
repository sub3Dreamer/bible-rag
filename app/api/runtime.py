"""Bound local backend work and cache successful searches within one process."""
import asyncio
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from functools import partial
from time import monotonic

from langsmith import tracing_context


class BackendBusy(Exception):
    pass


class RequestExpired(Exception):
    pass


class LocalRuntime:
    def __init__(self, *, timeout=30.0, cache_size=64, cache_ttl=60.0):
        self.timeout = timeout
        self.cache_size = cache_size
        self.cache_ttl = cache_ttl
        self.cache = OrderedDict()
        self.cache_counts = Counter()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.active = None

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.cache.clear()

    def deadline(self):
        return monotonic() + self.timeout

    async def run(self, deadline, function, *args, **kwargs):
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise RequestExpired()
        if self.active is not None and not self.active.done():
            raise BackendBusy()
        with tracing_context(enabled=False, parent=False):
            context = copy_context()
        work = partial(context.run, function, *args, **kwargs)
        self.active = future = asyncio.get_running_loop().run_in_executor(self.executor, work)
        # Keep the slot occupied and consume late exceptions if the client stops waiting.
        future.add_done_callback(self._consume_exception)
        try:
            done, _ = await asyncio.wait((future,), timeout=remaining)
            if not done:
                raise RequestExpired()
            return future.result()
        finally:
            if future.done() and self.active is future:
                self.active = None

    @staticmethod
    def _consume_exception(future):
        if not future.cancelled():
            future.exception()

    async def search(self, service, query, deadline):
        if deadline <= monotonic():
            raise RequestExpired()
        key = (query.question, query.translation_id, query.k)
        if key in self.cache:
            expires, chunks = self.cache.pop(key)
            if expires > monotonic():
                self.cache_counts["hit"] += 1
                self.cache[key] = expires, chunks
                return [dict(chunk) for chunk in chunks]
        self.cache_counts["miss"] += 1
        chunks = await self.run(deadline, service.retriever.search, **query.model_dump())
        if self.cache_size and self.cache_ttl:
            self.cache[key] = monotonic() + self.cache_ttl, [dict(chunk) for chunk in chunks]
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return chunks
