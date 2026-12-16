"""Local dev diagnostics. Only categorical outcomes and equality groups leave memory."""
from contextlib import redirect_stderr, redirect_stdout
import json
import os
import sys
from unittest.mock import patch

from scripts.answer_quality import FIELDS, JUDGE, grade
from scripts.benchmark_generators import evidence_errors, local_api, prepare_dev
from scripts.benchmark_integrated import OPTIONS, measure
from scripts.check_api import LocalSocketAudit
from scripts.check_quality_regression import BASE_HASH, MODEL, REFERENCE, RESULTS

TARGETS = ("q003", "q010", "q024")


def group(values, value):
    if value not in values:
        values.append(value)
    return values.index(value) + 1


def reason(row, generation, chunks, normalize):
    if row["status"] != "abstained":
        return row["status"]
    if not generation["source_ids"]:
        return "no_sources"
    return sorted(evidence_errors(generation, chunks, normalize)) or ["rejected_evidence"]


def verdict(row):
    if "verdict" not in row:
        return "ungraded"
    if row["verdict"] is None:
        return "invalid"
    return "".join(str(int(row["verdict"][k])) for k in FIELDS)


def run():
    ref = json.loads((RESULTS / REFERENCE).read_text(encoding="utf8"))
    if ref["dataset_sha256"] != BASE_HASH or ref["graph"] != OPTIONS or ref["split"] != "dev":
        raise ValueError("Reference mismatch")
    old = {r["id"]: r for r in ref["results"][MODEL]["rows"]["baseline"]}
    service, dev, expected = prepare_dev()
    from app.rag.graph import BibleRAGGraph

    def preload(name):
        local_api("/api/generate", dict(model=name, prompt="", stream=False))
        info = next(m for m in local_api("/api/ps")["models"] if m["name"] == name)
        if info["digest"] != ref["results"][name]["digest"]:
            raise ValueError("Model mismatch")

    if service.generator.llm.model != MODEL:
        raise ValueError("Unexpected default")
    preload(MODEL)
    graph = BibleRAGGraph(service, **OPTIONS)
    pending, samples = [], []
    targets = {q["id"]: q for q, _ in dev if q["id"] in TARGETS}

    def sample(mode, item):
        key = item["id"]
        captured = []
        generate = service.generate_answer

        def capture(question, chunks):
            output = generate(question, chunks)
            captured.append((chunks, output))
            return output

        with patch.object(service, "generate_answer", capture):
            row = measure(service, service, item, pending)
        if row.get("retrieval_ids") != expected[key] or expected[key] != old[key]["retrieval_ids"]:
            raise ValueError("Ranking or generation mismatch")
        if key in TARGETS:
            chunks, output = captured[0]
            samples.append((mode, row, output, reason(row, output, chunks, service.normalize_text)))

    for item, _ in dev:
        sample("sequential", item)
    for i, (item, _) in enumerate(dev):
        if i % 2:
            measure(graph, service, item, pending)
        sample("alternating", item)
        if not i % 2:
            measure(graph, service, item, pending)
    for key in reversed(TARGETS):
        for _ in range(2):
            sample("repeat", targets[key])

    preload(JUDGE)
    # Preserve the original queue order before regrading identical target inputs.
    for row, payload in pending:
        row["verdict"] = grade(local_api, payload)
    payloads = {id(row): payload for row, payload in pending}
    result = {}
    for key in TARGETS:
        generations, inputs, runs = [], [], []
        for mode, row, output, status in samples:
            if row["id"] != key:
                continue
            entry = dict(mode=mode, generation=group(generations, output), status=status,
                         original_sources=row["source_ids"] == old[key]["source_ids"])
            if id(row) in payloads:
                payload = payloads[id(row)]
                entry["input"] = group(inputs, payload)
                entry["grades"] = [verdict(row), verdict(dict(verdict=grade(local_api, payload)))]
            runs.append(entry)
        result[key] = dict(reference=verdict(old[key]), runs=runs)
    return result


if __name__ == "__main__":
    audit = LocalSocketAudit()
    sys.addaudithook(audit)
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            result = run()
            if audit.counts["blocked"]:
                raise PermissionError
    except Exception as exc:
        raise SystemExit(f"Diagnostic failed ({type(exc).__name__}) {audit.counts}") from None
    print(json.dumps(result))
