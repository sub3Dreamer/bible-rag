"""Stage 12-7. Offline, dev-only, no questions or generated text in reports."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from hashlib import sha256
import json
import os
import platform
from statistics import mean
import sys
from time import perf_counter
from types import SimpleNamespace

from app.rag.event_context import restore_event
from app.rag.retrieval_diagnostics import measure
from scripts import benchmark_strategies as s
from scripts.benchmark_e5 import peak_mib
from scripts.benchmark_event_hybrid import compare, engines
from scripts.benchmark_generators import evaluate_one, gold_for, local_api, prepare_dev, summarize
from scripts.compare_web import build_mapping, reference_search
from scripts.retrieval_evaluation_common import summarize_categories, summarize_results


class Path:
    """Retain the pre-cutoff candidate list without changing CE depth."""
    def __init__(self, name, methods, mapping):
        self.name, self.methods, self.mapping = name, methods, mapping

    def retrieve(self, question):
        m, name = self.methods, self.name
        if name == "metadata":
            key = self.mapping.match(question)
            return list(self.mapping.by_id.get(key, ()))[:50], "match" if key else "missing"
        if name == "auto":
            if self.mapping.match(question) is not None:
                return m["weighted"].search(question, k=50), "weighted"
            base = m["baseline"]
            rows, _, selection = reference_search(base, SimpleNamespace(question=question, k=50),
                                                  base.search(question, k=50))
            if selection.hint_status == "unavailable":
                raise RuntimeError("Local prediction unavailable")
            return rows, selection.hint_status
        if name in ("fixed", "routed"):
            router = m[name]
            plan = router.classify(question, k=5)
            if plan.strategy != "hybrid":
                route, rows = router.execute(plan, question, k=50)
                if route != "hybrid":
                    return rows, route
            return m["bigram"].search(question, k=50), "hybrid"
        return m[name].search(question, k=50), name

    def search(self, question):
        candidates, route = self.retrieve(question)
        if self.name == "fixed" and route == "hybrid":
            frozen = SimpleNamespace(search=lambda *args, **kwargs: candidates[:10])
            ce = self.methods["fixed"].hybrid
            hits = s.RerankedRetriever(frozen, ce.model, 10).search(question, k=5)
        else:
            hits = candidates[:5]
        return candidates, hits, route


def ids(rows):
    return [r["chunk_id"] for r in rows]


def retrieval(path, dev):
    path.search(dev[0]["question"])
    first, changed, rows, negatives = {}, set(), [], []
    for repeat in range(3):
        for item in dev:
            qid = item["id"]
            start = perf_counter()
            candidates, hits, route = path.search(item["question"])
            ms = (perf_counter() - start) * 1000
            if repeat == 0:
                first[qid] = hits
            if ids(first[qid]) != ids(hits):
                changed.add(qid)
            if not item["answerable"]:
                negatives.append(dict(id=qid, route=route, ids=ids(hits)))
                continue
            gold = gold_for(item)
            pool = measure(candidates, gold)
            rows.append(dict(id=qid, category=item["category"], route=route, search_time_ms=ms,
                             candidate_hit=pool["hit"], candidate_recall=pool["recall"],
                             candidate_rank=pool["first_rank"], **measure(hits, gold)))
    positive_ids = {q["id"] for q in dev if q["answerable"]}
    return first, dict(samples=rows, summary=summarize_results(rows), by_category=summarize_categories(rows),
                       changed_ids=sorted(changed), negative=negatives,
                       first_run_ids={i: ids(first[i]) for i in first if i in positive_ids},
                       candidate_hit=mean(x["candidate_hit"] for x in rows),
                       candidate_recall=mean(x["candidate_recall"] for x in rows))


def context(hits, mode, builder, mapping, key):
    if mode == "event" and key is not None:
        restored = restore_event(hits, mapping.by_id[key], mapping.ranges[key],
                                 builder.count_tokens, budget=s.BUDGET)
        return restored.passages, restored.tokens, restored.status
    passages, tokens = builder.build(hits, "parent" if mode == "parent" else "top5", s.BUDGET)
    return passages, tokens, "original"


def contexts(name, first, dev, builder, mapping, inputs, *, modes=None):
    if modes is None:
        modes = ["top5", "parent"]
        if name in ("metadata", "weighted", "auto"):
            modes.append("event")
    report = {}
    for mode in modes:
        rows, keys = [], {}
        for item in dev:
            qid = item["id"]
            start = perf_counter()
            docs, tokens, status = context(first[qid], mode, builder, mapping, mapping.match(item["question"]))
            elapsed = (perf_counter() - start) * 1000
            key = (qid, tuple((p["chunk_id"], p["text"]) for p in docs))
            if key not in inputs:
                inputs[key] = (len(inputs), item, docs)
            keys[qid] = inputs[key][0]
            if item["answerable"]:
                rows.append(dict(id=qid, category=item["category"], ids=ids(docs), tokens=tokens,
                                 status=status, search_time_ms=elapsed, **measure(docs, gold_for(item))))
        report[mode] = dict(rows=rows, inputs=keys, summary=summarize_results(rows),
                            by_category=summarize_categories(rows))
    return report


def persist(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as f:
        json.dump(data, f, allow_nan=False)
    tmp.replace(path)


def run():
    rag, cached, expected = prepare_dev()
    dev = [item for item, _ in cached]
    base = rag.retriever
    chunks = base.bm25_retriever.chunks
    mapping = build_mapping(base)[True]
    methods = engines(base.dense_retriever, chunks, mapping)
    methods["routed"] = s.QueryRouter(methods["bigram"], methods["fixed"].lexical, chunks)
    tokenizer = base.dense_retriever.embeddings.model.tokenizer
    builder = s.ContextBuilder(chunks, lambda text: len(tokenizer.encode(
        text, add_special_tokens=False, truncation=False)))
    labels = {k: [v, [r.model_dump() for r in mapping.ranges[k]]] for k,v in mapping.labels.items()}
    digest = sha256(json.dumps(labels, sort_keys=True).encode()).hexdigest()
    model = rag.generator.llm.model
    local_api("/api/generate", dict(model=model, prompt="", stream=False, options={"num_ctx":4096}))
    info = next(m for m in local_api("/api/ps")["models"] if m["name"] == model)
    now = datetime.now().astimezone()
    target = s.RESULTS / f"ablation_dev_{now:%Y%m%d_%H%M%S_%f}.json"
    results, inputs, generations = {}, {}, []
    report = dict(dataset=s.BASE_HASH, split="dev", catalog_count=len(labels), catalog_hash=digest,
                  matches=[q["id"] for q in dev if mapping.match(q["question"]) is not None],
                  timestamp=now.isoformat(), model=model, digest=info["digest"], vram=info["size_vram"],
                  python=platform.python_version(), ollama=local_api("/api/version")["version"],
                  dense="multilingual-e5-small", reranker=s.MODEL, top_k=5, candidate_k=50, rrf_k=10,
                  budget=s.BUDGET, repeats=3, warmup=1, results=results, generations=generations)
    for name in ("baseline", "bigram", "routed", "fixed", "metadata", "weighted", "auto"):
        first, result = retrieval(Path(name, methods, mapping), dev)
        if name == "baseline" and any(ids(first[i]) != v for i, v in expected.items()):
            raise ValueError("Baseline mismatch")
        results[name] = result
        result["contexts"] = contexts(name, first, dev, builder, mapping, inputs)
        result["vs_base"] = compare(results["baseline"], result)
        report["peak_mib"] = peak_mib()
        persist(target, report)
        print(name, result["summary"], result["candidate_recall"], result["vs_base"]["rank_loss"],
              result["changed_ids"], len(inputs), file=sys.__stdout__, flush=True)
    for result in results.values():
        result["vs_fixed"] = compare(results["fixed"], result)
    for idx, item, docs in inputs.values():
        generations.append(evaluate_one(rag, item, docs))
        if (idx+1) % 20 == 0:
            persist(target, report)
            print(idx+1, "/", len(inputs), file=sys.__stdout__, flush=True)
    for result in results.values():
        for section in result["contexts"].values():
            section["generation"] = summarize([generations[i] for i in section["inputs"].values()])
    report.update(peak_mib=peak_mib(), complete=True)
    persist(target, report)
    return target.name, report


if __name__ == "__main__":
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, report = run()
    except Exception as exc:
        import traceback
        raise SystemExit((type(exc).__name__, [(x.name,x.lineno) for x in traceback.extract_tb(exc.__traceback__)])) from None
    print(filename, report["peak_mib"], report["matches"])
