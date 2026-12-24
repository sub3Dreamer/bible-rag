"""12-4 event diagnostics. Authored separately from the catalog, no KRV text."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import json
import os
import sys

# Freeze the wording and target excerpts before retrieval. These are not service rules.
PROBES = (
    ("노아의 방주에 대해서 설명해 주세요!", "GEN 7:7-10"),
    ("바벨탑을 설명해 주세요!", "GEN 11:7-9"),
    ("아브라함의 부르심에 대해서 알려 주세요.", "GEN 12:1-4"),
    ("홍해 도하에 대해서 설명해 주세요.", "EXO 14:21-22"),
    ("십계명을 설명해 주세요!", "EXO 20:3-5"),
    ("여리고 성 함락에 대해서 알려 주세요.", "JOS 6:20-21"),
    ("다윗과 골리앗에 대해서 설명해 주세요!", "1SA 17:48-50"),
    ("솔로몬의 재판을 설명해 주세요.", "1KI 3:25-28"),
    ("갈멜산 대결에 대해서 설명해 주세요.", "1KI 18:36-39"),
    ("다니엘과 사자굴에 대해서 알려 주세요!", "DAN 6:21-23"),
    ("마른 뼈 환상을 설명해 주세요.", "EZK 37:7-10"),
    ("요나와 큰 물고기에 대해서 설명해 주세요.", "JON 1:17-17"),
    ("달란트 비유에 대해서 설명해 주세요!", "MAT 25:14-18"),
    ("열 처녀 비유를 설명해 주세요!", "MAT 25:1-4"),
    ("포도원 품꾼 비유에 대해서 설명해 주세요.", "MAT 20:8-12"),
    ("씨 뿌리는 자의 비유를 설명해 주세요!", "MAT 13:3-8, MRK 4:3-8, LUK 8:5-8"),
    ("탕자의 비유를 설명해 주세요!", "LUK 15:20-24"),
    ("부자와 나사로에 대해서 알려 주세요!", "LUK 16:22-25"),
    ("가나의 혼인 잔치에 대해서 설명해 주세요.", "JHN 2:7-10"),
    ("오순절 성령 강림을 설명해 주세요.", "ACT 2:1-4"),
)
CONTROLS = {
    "ambiguous": ("불에 대해서 설명해 주세요", "산에서 있었던 사건을 설명해 주세요", "두 형제 이야기 알려 주세요"),
    "namesake": ("야고보의 행적을 설명해 주세요", "요셉이 등장하는 대목 알려 주세요", "마리아 이야기를 설명해 주세요"),
    "multiple": ("홍해 도하와 요단강 도하 비교", "탕자의 비유와 달란트 비유의 차이", "다윗과 솔로몬의 즉위 과정을 비교해 주세요"),
    "unrelated": ("노아의 방주 모형 가격 알려 주세요", "포도원 근로계약서 양식", "사자굴이라는 영화의 상영 시간표"),
}


def cases():
    from scripts.holdout_review import gold, normalized, prior
    from scripts.domain_review import passage, parse_ranges, DB_PATH
    from types import SimpleNamespace

    past = set(prior()[0])
    items = []
    for i, (query, spec) in enumerate(PROBES, 1):
        ranges = list(parse_ranges(spec))
        passage(SimpleNamespace(passage_ranges=ranges), DB_PATH)
        item = gold((f"e{i:02}", "event", query, spec))
        # Parallel Gospel accounts are alternatives, not jointly required.
        item["relevant_groups"] = [[r.model_dump()] for r in ranges]
        items.append(item)
    for group, queries in CONTROLS.items():
        for q in queries:
            items.append(dict(id=f"n{len(items)+1}", category=group, question=q, answerable=False))
    names = {normalized(q["question"]) for q in items}
    if len(names) != len(items) or names & past:
        raise ValueError("Duplicate wording")
    return items


def evaluate():
    from app.rag.event_retriever import EventRetriever
    from app.rag.event_hybrid import EventHybrid
    from app.rag.hybrid_retriever import HybridRetriever
    from app.rag.domain_metadata import validate_catalog
    from scripts.domain_review import Review
    from scripts.benchmark_ablation import Path, retrieval, build_mapping, compare
    from scripts.benchmark_bm25_tokenizers import TOKENIZERS
    from scripts.holdout_review import fingerprint

    items = cases()
    if fingerprint(items) != "5504db68807fa3543e3858a22f0be61a79db22d7655b0d2ac5c68ab50deb48bd":
        raise ValueError("Probe set changed")
    base = HybridRetriever()
    mapping = build_mapping(base)[False]
    review = Review()
    catalog = validate_catalog(review.items.values(), review.database)
    if set(mapping.labels) != {e.event_id for e in catalog.reviewed} or len(mapping.labels) != 78:
        raise ValueError("Approval mismatch")
    engine = EventRetriever(catalog, base.dense_retriever.embeddings, TOKENIZERS["bigram"])
    stats = {}
    for method in ("name", "bm25", "dense", "web"):
        counts = Counter()
        for item in items:
            q = item["question"]
            if method == "web":
                key = mapping.match(q)
            else:
                hits = engine.search(q, method, k=1)
                key = hits[0].event_id if hits else None
            counts[outcome(item, mapping.ranges.get(key, ()))] += 1
        stats[method] = dict(counts)
    methods = dict(baseline=base, weighted=EventHybrid(base, mapping, "weighted"))
    results = {}
    for name in methods:
        _, result = retrieval(Path(name, methods, mapping), items)
        results[name] = result
        stats[name] = {k: result[k] for k in ("summary", "candidate_recall", "changed_ids")}
    a, b = results.values()
    diff = compare(a, b)
    stats["lost"] = diff["lost"]
    stats["negative_changes"] = sum(x["ids"] != y["ids"] for x,y in zip(a["negative"], b["negative"]))
    stats["catalog"] = fingerprint([e.model_dump(mode="json") for e in catalog.reviewed])
    stats["cases"] = fingerprint(items)
    return stats


def outcome(item, ranges):
    if not item["answerable"]:
        return item["category"] if ranges else "fallback"
    if not ranges:
        return "miss"
    for group in item["relevant_groups"]:
        for g in group:
            for r in ranges:
                if (r.book_id == g["book_id"] and r.chapter == g["chapter"]
                        and r.start_verse <= g["end_verse"] and g["start_verse"] <= r.end_verse):
                    return "hit"
    return "wrong"


if __name__ == "__main__":
    from scripts.check_api import LocalSocketAudit
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", ANONYMIZED_TELEMETRY="False",
                      HF_HUB_DISABLE_TELEMETRY="1")
    audit = LocalSocketAudit()
    sys.addaudithook(audit)
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            report = evaluate()
            if audit.counts["blocked"]:
                raise PermissionError
    except Exception as exc:
        import traceback
        raise SystemExit((type(exc).__name__, [x.lineno for x in traceback.extract_tb(exc.__traceback__)])) from None
    print(json.dumps(report))
