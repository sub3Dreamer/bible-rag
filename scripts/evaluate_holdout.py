"""One diagnostic evaluation of the reviewed holdout; never update retrieval settings."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from hashlib import sha256
import json
import os
import platform

from scripts.holdout_review import PLAN, ROOT, load_frozen
from scripts.benchmark_ablation import (Path, build_mapping, compare, contexts, evaluate_one,
                                        local_api, peak_mib, persist, retrieval, s, summarize)
from app.rag.event_hybrid import EventHybrid


def claim(root, key):
    if (root / "result.json").exists():
        raise FileExistsError
    with (root / "started.json").open("x", encoding="utf8") as out:
        json.dump(dict(sha256=key, started=datetime.now().astimezone().isoformat()), out)


def run():
    frozen = load_frozen()
    if (ROOT / "started.json").exists():
        raise FileExistsError
    from app.api.main import local_service
    rag = local_service()
    base = rag.retriever
    mapping = build_mapping(base)[PLAN["include_drafts"]]
    labels = {k: [v, [r.model_dump() for r in mapping.ranges[k]]] for k, v in mapping.labels.items()}
    model = rag.generator.llm.model
    if (sha256(json.dumps(labels, sort_keys=True).encode()).hexdigest() != PLAN["catalog"]
            or model != PLAN["generator"] or base.candidate_k != PLAN["candidate_k"]
            or base.rrf_k != PLAN["rrf_k"] or s.BUDGET != PLAN["budget"]):
        raise ValueError("Configuration changed")
    local_api("/api/generate", dict(model=model, prompt="", stream=False, options={"num_ctx":4096}))
    info = next(m for m in local_api("/api/ps")["models"] if m["name"] == model)
    if not info["digest"].startswith(PLAN["model_id"]):
        raise ValueError("Model changed")
    tokenizer = base.dense_retriever.embeddings.model.tokenizer
    builder = s.ContextBuilder(base.bm25_retriever.chunks, lambda text: len(tokenizer.encode(
        text, add_special_tokens=False, truncation=False)))
    methods = dict(baseline=base, weighted=EventHybrid(base, mapping, "weighted"))
    items = frozen["payload"]["questions"]
    results, inputs, generations = {}, {}, []
    report = dict(sha256=frozen["sha256"], plan=PLAN, model_digest=info["digest"],
                  ollama=local_api("/api/version")["version"], python=platform.python_version(),
                  results=results, generations=generations, complete=False)
    path = ROOT / "result.json"
    claim(ROOT, report["sha256"])
    for name, mode in (("baseline", "top5"), ("auto", "event")):
        first, result = retrieval(Path(name, methods, mapping), items)
        result["context"] = contexts(name, first, items, builder, mapping, inputs, modes=[mode])[mode]
        results[name] = result
        persist(path, report)
    for idx, item, docs in inputs.values():
        generations.append(evaluate_one(rag, item, docs))
        persist(path, report)
    for result in results.values():
        result["generation"] = summarize([generations[i] for i in result["context"]["inputs"].values()])
    report.update(complete=True, peak_mib=peak_mib(), comparison=compare(results["baseline"], results["auto"]))
    persist(path, report)
    return report


if __name__ == "__main__":
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            report = run()
    except FileExistsError:
        raise SystemExit("Holdout already started. Preserve the run record.") from None
    except Exception as exc:
        raise SystemExit(f"Holdout unavailable ({type(exc).__name__}). Check review and run state.") from None
    print(report["sha256"])
    for name, row in report["results"].items():
        print(name, row["summary"], row["context"]["summary"], row["generation"])
