"""Compare selective routing on the existing pilot and missing-event controls."""
from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from app.rag.event_retriever import EventRetriever, MIN_LEXICAL_GAP, MIN_DENSE_GAP
from scripts.benchmark_events import EXPORT, FINGERPRINT, WORK, Review, cohort, load_notes, probes

POLICIES = ("name", "phrasing", "agreement", "margin")


def cases_for(catalog, embeddings, tokenizer):
    full = EventRetriever(catalog, embeddings, tokenizer)
    cases = list(probes(catalog.reviewed))
    for kind, query, expected in cases:
        yield full, kind, query, expected
    for item in catalog.reviewed:
        remaining = tuple(e for e in catalog.reviewed if e.event_id != item.event_id)
        reduced = EventRetriever(replace(catalog, reviewed=remaining), embeddings, tokenizer)
        for kind, query, expected in cases:
            if expected == item.event_id:
                yield reduced, "missing_" + kind, query, None


def evaluate(cases, policy, repeats=3):
    def predict(engine, question):
        hits = engine.route(question, lambda _: [], policy=policy)
        return hits[0].event_id if hits else None

    predict(cases[0][0], cases[0][2])
    rows, times, changed = [], [], set()
    for run in range(repeats):
        for index, (engine, kind, query, expected) in enumerate(cases):
            start = perf_counter()
            selected = predict(engine, query)
            times.append((perf_counter() - start) * 1000)
            if run == 0:
                result = "fallback" if selected is None else "correct" if selected == expected else "wrong"
                rows.append(dict(index=index, kind=kind, expected=expected, selected=selected, result=result))
            elif selected != rows[index]["selected"]:
                changed.add(index)
    groups = {kind: Counter(r["result"] for r in rows if r["kind"] == kind)
              for kind in sorted({r["kind"] for r in rows})}
    return dict(groups=groups, changed=sorted(changed), rows=rows,
                ms=[round(float(x), 4) for x in (np.mean(times), *np.percentile(times, [50, 95]))])


def run():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", ANONYMIZED_TELEMETRY="False")
    from app.rag.local_embeddings import LocalE5Embeddings
    from scripts.benchmark_bm25_tokenizers import TOKENIZERS

    review = Review()
    catalog, stats = cohort(review, EXPORT.read_bytes(), load_notes(review.key))
    cases = list(cases_for(catalog, LocalE5Embeddings(), TOKENIZERS["bigram"]))
    results = {p: evaluate(cases, p) for p in POLICIES}
    files = [Path(__file__), Path(__file__).with_name("benchmark_events.py"),
             Path(__file__).resolve().parents[1] / "app/rag/event_retriever.py"]
    report = dict(export=FINGERPRINT, source=review.key, stats=stats, results=results,
                  cases=len(cases), repeats=3, warmup=1, python=platform.python_version(),
                  device="cpu", model="intfloat/multilingual-e5-small", tokenizer="bigram",
                  lexical_gap=MIN_LEXICAL_GAP, dense_gap=MIN_DENSE_GAP,
                  hashes={f.name: sha256(f.read_bytes()).hexdigest() for f in files})
    path = WORK / f"routing_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    with path.open("x", encoding="utf8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
    return path.name, results


if __name__ == "__main__":
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, results = run()
    except Exception as exc:
        raise SystemExit(f"Routing pilot failed ({type(exc).__name__})") from None
    print(filename)
    for policy, metrics in results.items():
        print(policy, json.dumps(metrics["groups"]), metrics["ms"], len(metrics["changed"]))
