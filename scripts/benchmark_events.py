"""12-4 pilot on the frozen human-reviewed subset. Never log input text."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from app.rag.domain_metadata import Catalog, validate_catalog
from app.rag.event_retriever import EventRetriever
from scripts.domain_review import WORK, Review, digest, form, load_entries, passage
from scripts.domain_review_notes import LEVELS, load_notes

EXPORT = WORK / "reviewed_20261221_155135_114477.jsonl"
FINGERPRINT = "948e7b7718e5c27a58f8071e435458b338073e440b2b6fc89f2627787927a213"


def cohort(review, raw, notes):
    if sha256(raw).hexdigest() != FINGERPRINT or notes.keys() != review.items.keys():
        raise ValueError("Input changed")
    review.check_source()
    catalog = validate_catalog(review.items.values(), review.database)
    if tuple(load_entries(raw)) != catalog.reviewed:
        raise ValueError("Export mismatch")
    for item in catalog.reviewed:
        if digest(passage(item, review.database)) != review.proofs.get(item.event_id):
            raise ValueError("Passage changed")
    # The user explicitly excluded all tentative passes, including earlier approvals.
    selected = tuple(e for e in catalog.reviewed if notes[e.event_id].level in LEVELS[:2])
    original = {e.event_id: e for e in load_entries(review.source.read_bytes())}
    changes = Counter(f for e in selected for f, v in form(e).items()
                      if form(original[e.event_id])[f] != v)
    counts = Counter((LEVELS.index(notes[k].level), e.review_status)
                     for k, e in review.items.items())
    return (Catalog("krv", selected, catalog.ambiguous_names, catalog.shared_ranges),
            dict(states=[dict(level=i, status=s, count=n) for (i, s), n in counts.items()],
                 changes=changes, excluded=len(catalog.reviewed)-len(selected),
                 ranges=sum(len(e.passage_ranges) for e in selected),
                 types=Counter(e.event_type for e in selected)))


def label_probes(entries):
    for e in entries:
        yield "title", e.title, e.event_id
        for alias in e.aliases:
            yield "alias", alias, e.event_id
        yield "sentence", f"{e.title}에 대해 알려줘", e.event_id


def probes(entries):
    yield from label_probes(entries)
    # Handwritten development probes, separate from v3 and never indexed.
    descriptions = {
        "flood": "비가 내릴 때 동물들과 배 안에서 살아남은 가족은?",
        "shema": "부모가 집과 길에서 자녀에게 말씀을 가르치라는 곳",
        "naaman": "강물에 일곱 번 들어가 병이 나은 외국 군인 이야기",
        "ark": "다윗이 춤을 추며 거룩한 궤를 성으로 들여오는 장면",
        "temple": "왕이 기도를 마친 뒤 하늘에서 불이 내려와 제물을 태운 때",
        "return": "앗수르와 군마를 의지하지 말고 주께 돌아가라는 예언",
        "prayer": "예수님이 제자들에게 매일 먹을 것과 죄 사함을 구하도록 가르치신 대목",
        "mustard": "아주 작은 씨가 커져서 새들이 가지에 머무는 이야기",
        "talents": "주인이 여행을 떠난 동안 돈을 땅에 묻어 둔 종은 어떻게 됐나요?",
        "sheep": "아흔아홉 마리를 두고 한 마리를 찾아가는 목자",
        "cross": "예수님이 숨을 거두기 전 어머니를 제자에게 부탁한 장면",
        "risen": "무덤 앞에서 동산지기인 줄 알았던 분이 여인의 이름을 부르는 장면",
        "faith": "아벨과 에녹과 노아가 나란히 모범으로 소개되는 곳",
        "mutual": "눈에 보이는 형제를 미워하면서 하나님을 사랑한다고 할 수 있나요?",
        "hospitality": "가이오가 순회하는 형제들을 도운 일과 디오드레베를 대조하는 편지",
        "new_world": "처음 세계가 사라지고 거룩한 도성이 내려오는 환상",
    }
    if descriptions.keys() != {e.event_id for e in entries}:
        raise ValueError("Unexpected pilot cohort")
    for key, query in descriptions.items():
        yield "description", query, key
    yield from negative_probes()


def negative_probes():
    for kind, queries in {
        "ambiguous": ("사랑", "기도", "마리아", "요한", "성전", "믿음"),
        "multiple": ("노아의 홍수와 주기도문", "달란트 비유와 겨자씨 비유를 비교해줘"),
        "unrelated": ("내일 날씨", "자동차 정비", "컴퓨터 메모리"),
        "outside": ("선한 사마리아인의 비유",),
    }.items():
        for query in queries:
            yield kind, query, None


def measure(engine, cases, method, repeats=3):
    engine.search(cases[0][1], method)
    times, rows, changed = [], [], set()
    for run in range(repeats):
        for i, (kind, query, expected) in enumerate(cases):
            start = perf_counter()
            ids = [hit.event_id for hit in engine.search(query, method)]
            times.append((perf_counter() - start) * 1000)
            if not run:
                rows.append(dict(kind=kind, expected=expected, ids=ids))
            elif rows[i]["ids"] != ids:
                changed.add(i)
    summary = {}
    for kind in sorted({row["kind"] for row in rows}):
        group = [row for row in rows if row["kind"] == kind]
        summary[kind] = dict(n=len(group), returned=sum(bool(r["ids"]) for r in group))
        if group[0]["expected"] is not None:
            ranks = [r["ids"].index(r["expected"])+1 for r in group if r["expected"] in r["ids"]]
            summary[kind].update(top1=ranks.count(1), hit5=len(ranks),
                                 mrr5=sum(1/r for r in ranks)/len(group))
    return dict(summary=summary, rows=rows, changed=len(changed),
                ms=[round(float(v), 3) for v in (np.mean(times), *np.percentile(times, [50, 95]))])


def run():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", ANONYMIZED_TELEMETRY="False")
    from app.rag.local_embeddings import LocalE5Embeddings
    from scripts.benchmark_bm25_tokenizers import TOKENIZERS

    review = Review()
    catalog, stats = cohort(review, EXPORT.read_bytes(), load_notes(review.key))
    engine = EventRetriever(catalog, LocalE5Embeddings(), TOKENIZERS["bigram"])
    cases = list(probes(catalog.reviewed))
    results = {m: measure(engine, cases, m) for m in ("name", "bm25", "dense")}
    path = WORK / f"events_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    with path.open("x", encoding="utf8") as out:
        json.dump(dict(export=FINGERPRINT, source=review.key, stats=stats, results=results,
                       repeats=3, warmup=1, python=platform.python_version(), device="cpu",
                       model="intfloat/multilingual-e5-small", tokenizer="bigram", k=5,
                       script=sha256(Path(__file__).read_bytes()).hexdigest()),
                  out, indent=2, allow_nan=False)
    return path.name, stats, results


if __name__ == "__main__":
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            filename, stats, results = run()
    except Exception as exc:
        raise SystemExit(f"Pilot failed ({type(exc).__name__})") from None
    print(filename, stats)
    for name, result in results.items():
        print(name, result["summary"], result["ms"], result["changed"])
