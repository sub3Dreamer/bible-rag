"""Local boundary checks using registered ranges, not independent retrieval gold."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from hashlib import sha256
import json
import os
import platform

from app.rag.context_expansion import ContextBuilder
from app.rag.evaluator import collect_verse_ids
from app.rag.event_context import restore_event
from scripts.domain_review import WORK


def run():
    from app.api.main import local_service
    from scripts.compare_web import build_mapping
    hybrid = local_service().retriever
    mapping = build_mapping(hybrid)[True]
    tokenizer = hybrid.dense_retriever.embeddings.model.tokenizer

    def tokens(text):
        return len(tokenizer.encode(text, truncation=False, add_special_tokens=False))

    builder = ContextBuilder(hybrid.bm25_retriever.chunks, tokens)
    rows = []
    for key, spans in mapping.ranges.items():
        expected = collect_verse_ids([s.model_dump() for s in spans])
        children = mapping.by_id[key]
        hits = children[:5]
        parent, _ = builder.build(hits, "parent", 2048)
        restored = restore_event(hits, children, spans, tokens)
        actual = collect_verse_ids(restored.passages)
        if restored.status == "restored":
            assert actual == expected and restored.tokens <= 2048
            assert sum(p["end_verse"] - p["start_verse"] + 1 for p in restored.passages) == len(actual)
            assert {cid for p in restored.passages for cid in p["source_chunk_ids"]} == {
                c["chunk_id"] for c in children}
        else:
            assert restored.status == "over_budget" and not actual and restored.tokens > 2048
        rows.append(dict(id=key, ranges=len(spans), target=len(expected),
                         top5_full=expected <= collect_verse_ids(hits),
                         parent_full=expected <= collect_verse_ids(parent),
                         top5_extra=len(collect_verse_ids(hits)-expected),
                         parent_extra=len(collect_verse_ids(parent)-expected),
                         status=restored.status, tokens=restored.tokens,
                         ids=[p["chunk_id"] for p in restored.passages]))
    fingerprint = sha256(json.dumps({k: [s.model_dump() for s in v] for k, v in mapping.ranges.items()},
                                    sort_keys=True).encode()).hexdigest()
    path = WORK / f"event_context_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    with path.open("x", encoding="utf8") as out:
        json.dump(dict(rows=rows, python=platform.python_version(), ranges_sha256=fingerprint,
                       budget=2048, tokenizer="multilingual-e5-small"), out, indent=2)
    return path.name, fingerprint, rows


if __name__ == "__main__":
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, fingerprint, rows = run()
    except Exception as exc:
        raise SystemExit(f"Boundary check failed ({type(exc).__name__})") from None
    print(filename, fingerprint, len(rows), Counter(r["status"] for r in rows))
    print({k: sum(r[k] for r in rows) for k in ("ranges", "top5_full", "parent_full", "top5_extra", "parent_extra")})
    print([r for r in rows if r["id"] == "samaritan" or r["status"] != "restored"])
