"""Catalog construction checks only. Keep these probes separate from dev."""
from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
from copy import copy
from datetime import datetime
from itertools import chain
import json
import os
from types import SimpleNamespace

from app.rag.evaluator import collect_verse_ids
from app.rag.event_hybrid import EventHybrid
from scripts.benchmark_ablation import context, ids, s
from scripts.benchmark_events import label_probes, negative_probes
from scripts.compare_web import build_mapping


def control(mapping):
    entries = [SimpleNamespace(event_id=k, title=v[0], aliases=v[1:]) for k, v in mapping.labels.items()]
    counts = {}
    for kind, query, expected in chain(label_probes(entries), negative_probes()):
        if kind == "outside":  # This historical negative is now registered.
            continue
        if expected is not None and expected not in mapping.labels:
            continue
        found = mapping.match(query)
        group = counts.setdefault(kind, Counter())
        group["total"] += 1
        if found is not None:
            group["correct" if found == expected else "wrong"] += 1
        if expected is not None:
            reduced = copy(mapping)
            reduced.names = {n: keys - {expected} for n, keys in mapping.names.items() if keys - {expected}}
            missing = counts.setdefault("removed", Counter())
            missing["total"] += 1
            missing["wrong"] += int(reduced.match(query) is not None)
    return counts


def run():
    from app.api.main import local_service
    base = local_service().retriever
    mapping = build_mapping(base)[True]
    tokenizer = base.dense_retriever.embeddings.model.tokenizer
    builder = s.ContextBuilder(base.bm25_retriever.chunks, lambda t: len(tokenizer.encode(
        t, add_special_tokens=False, truncation=False)))
    weighted = EventHybrid(base, mapping, "weighted")
    rows = []
    for key, labels in mapping.labels.items():
        title = labels[0]
        target = collect_verse_ids([x.model_dump() for x in mapping.ranges[key]])
        match = mapping.match(title)
        hits = weighted.search(title, k=5)
        row = dict(id=key, matched=match == key, ids=ids(hits))
        for mode in ("top5", "parent", "event"):
            docs, tokens, status = context(hits, mode, builder, mapping, match)
            actual = collect_verse_ids(docs)
            row[mode] = dict(full=target <= actual, extra=len(actual-target), status=status, tokens=tokens)
        rows.append(row)
    checks = control(mapping)
    path = s.RESULTS / f"ablation_controls_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    with path.open("x", encoding="utf8") as f:
        json.dump(dict(probes=checks, rows=rows, budget=s.BUDGET), f)
    return path.name, checks, rows


if __name__ == "__main__":
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, checks, rows = run()
    except Exception as exc:
        raise SystemExit(type(exc).__name__) from None
    print(filename, checks, sum(r["matched"] for r in rows))
    for mode in ("top5", "parent", "event"):
        print(mode, sum(r[mode]["full"] for r in rows), sum(r[mode]["extra"] for r in rows),
              Counter(r[mode]["status"] for r in rows))
