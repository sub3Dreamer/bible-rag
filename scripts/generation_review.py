"""Build the sanitized dev benchmark or review a fresh run in a local terminal."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
import os
import random
import re
import sys

from app.ingestion.loader import load_jsonl
from app.rag.evaluator import normalize_relevant_groups
from scripts.answer_quality import FIELDS
from scripts.benchmark_generators import BASE_HASH, DATASET, MODELS, RESULTS, gold_for, run

BASELINE = RESULTS / "generators_dev_20261215_103429_139821.json"
MANIFEST = RESULTS.parent / "generation_dev_v1.json"
CONDITIONS = tuple(m + suffix for m in MODELS for suffix in ("", "/extractive"))
RUBRIC = 1


def cases():
    if hashlib.sha256(DATASET.read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError("Dataset changed")
    dev = [q for q in load_jsonl(str(DATASET)) if q["split"] == "dev"]
    if len({q["id"] for q in dev}) != 30 or len(dev) != 30 or sum(q["answerable"] for q in dev) != 28:
        raise ValueError("Unexpected cohort")
    result = {}
    for q in dev:
        groups = normalize_relevant_groups(**gold_for(q)) if q["answerable"] else []
        if bool(groups) != q["answerable"]:
            raise ValueError("Missing evidence groups")
        result[q["id"]] = dict(answerable=q["answerable"], evidence_groups=[
            [[v["book_id"], v["chapter"], v["start_verse"], v["end_verse"]] for v in group]
            for group in groups])
    return result


def index_rows(results, cohort):
    if set(results) != set(CONDITIONS):
        raise ValueError("Unexpected conditions")
    indexed = {}
    for name in CONDITIONS:
        rows = results[name]["rows"]
        if len(rows) != len(cohort) or {r["id"] for r in rows} != set(cohort):
            raise ValueError("Duplicate or missing cases")
        for r in rows:
            if r["answerable"] != cohort[r["id"]]["answerable"]:
                raise ValueError("Changed answerability")
            indexed[name, r["id"]] = r
    return indexed


def manifest():
    cohort = cases()
    raw = BASELINE.read_bytes()
    baseline = json.loads(raw)
    if baseline["dataset_sha256"] != BASE_HASH:
        raise ValueError("Baseline mismatch")
    rows = index_rows(baseline["results"], cohort)
    for qid, case in cohort.items():
        case["baseline_status"] = {name: rows[name, qid]["status"] for name in CONDITIONS}
    return dict(rubric=RUBRIC, dataset_sha256=BASE_HASH, split="dev", baseline=BASELINE.name,
                baseline_sha256=hashlib.sha256(raw).hexdigest(), cases=cohort)


def agreement(pairs):
    """Human labels first. Kappa is undefined for an empty or constant identical pair."""
    counts = Counter(pairs)
    n = sum(counts.values())
    tp, tn = counts[True, True], counts[False, False]
    fp, fn = counts[False, True], counts[True, False]
    expected = (tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)
    denominator = n * n - expected
    return dict(n=n, tp=tp, tn=tn, fp=fp, fn=fn, agreement=(tp + tn) / n if n else None,
                kappa=(n * (tp + tn) - expected) / denominator if denominator else None)


def summarize(rows, labels, cohort):
    metrics = {}
    for name in CONDITIONS:
        group = [(r, labels.get(key)) for key, r in rows.items() if key[0] == name]
        paired = [(r["verdict"], label) for r, label in group
                  if label and r["status"] == "accepted" and r.get("verdict") is not None]
        metrics[name] = dict(
            cases=len(group), reviewed=sum(bool(label) for _, label in group),
            changed_status=sum(r["status"] != cohort[r["id"]]["baseline_status"][name]
                               for r, _ in group),
            decision=agreement((label["should_answer"], r["status"] == "accepted")
                               for r, label in group if label),
            **{key: agreement((label[key], judge[key]) for judge, label in paired)
               for key in FIELDS})
    return metrics


class Session:
    def capture(self, cached, pending):
        self.context = {q["id"]: (q["question"], [c["text"] for c in chunks])
                        for q, chunks in cached}
        self.answers = {id(row): payload for row, payload in pending}

    def prompt(self, row):
        question, chunks = self.context[row["id"]]
        print("\n질문", question, "\n검색 자료", *chunks, sep="\n")
        choice = choose("자료만으로 충분히 답할 수 있습니까?")
        if choice is None:
            return None
        label = dict(should_answer=choice)
        if row["status"] == "accepted":
            payload = self.answers[id(row)]
            print("답변", payload["answer"], "인용", *payload["quotes"], sep="\n")
            for key, text in zip(FIELDS, ("인용이 직접 관련됩니까?", "모든 주장이 인용으로 뒷받침됩니까?",
                                          "질문의 모든 요구에 답했습니까?"), strict=True):
                choice = choose(text)
                if choice is None:
                    return None
                label[key] = choice
        return label


def choose(text):
    while True:
        value = input(text + " [y/n/s 건너뛰기/q 종료] ").strip().lower()
        if value == "q":
            raise StopIteration
        if value in ("y", "n", "s"):
            return {"y": True, "n": False, "s": None}[value]


def replay(path, cohort):
    if not re.fullmatch(r"generators_dev_\d{8}_\d{6}_\d{6}\.review\.jsonl", path):
        raise ValueError("Invalid review name")
    with (RESULTS / path).open(encoding="utf8") as stream:
        header = json.loads(next(stream))
        source = RESULTS / path.replace(".review.jsonl", ".json")
        raw = source.read_bytes()
        if (header["source"] != source.name or header["sha256"] != hashlib.sha256(raw).hexdigest()
                or header["rubric"] != RUBRIC or header["dataset_sha256"] != BASE_HASH):
            raise ValueError("Review mismatch")
        report = json.loads(raw)
        if report["dataset_sha256"] != BASE_HASH:
            raise ValueError("Dataset mismatch")
        rows = index_rows(report["results"], cohort)
        labels = {}
        for line in stream:
            entry = json.loads(line)
            key = entry["condition"], entry["id"]
            label = entry["label"]
            fields = {"should_answer"}
            if rows[key]["status"] == "accepted":
                fields.update(FIELDS)
            if key in labels or set(label) != fields or any(type(v) is not bool for v in label.values()):
                raise ValueError("Invalid label")
            labels[key] = label
    return summarize(rows, labels, cohort)


def main(mode, filename=None):
    if mode == "human" and not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise ValueError("Interactive terminal required")
    session = Session()
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        spec = manifest()
        if mode == "build":
            with MANIFEST.open("x", encoding="utf8") as out:
                json.dump(spec, out, ensure_ascii=False, indent=2)
        elif spec != json.loads(MANIFEST.read_text(encoding="utf8")):
            raise ValueError("Manifest mismatch")
        if mode == "human":
            filename, results = run(True, True, review_session=session)
            source = RESULTS / filename
        else:
            source = BASELINE
            results = json.loads(source.read_bytes())["results"]
        cohort = spec["cases"]
        rows = index_rows(results, cohort)
    if mode == "score":
        print(json.dumps(replay(filename, cohort)))
        return
    print("dev", len(cohort), "conditions", len(CONDITIONS), "rows", len(rows),
          "accepted", sum(r["status"] == "accepted" for r in rows.values()))
    if mode != "human":
        return
    labels = {}
    keys = sorted(rows)
    random.Random(42).shuffle(keys)
    target = source.with_suffix(".review.jsonl")
    header = dict(source=source.name, sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  rubric=RUBRIC, dataset_sha256=BASE_HASH, seed=42)
    with target.open("x", encoding="utf8") as out:
        print(json.dumps(header), file=out, flush=True)
        try:
            for i, key in enumerate(keys, 1):
                print(i, "/", len(keys))
                label = session.prompt(rows[key])
                if label:
                    labels[key] = label
                    print(json.dumps(dict(condition=key[0], id=key[1], label=label)), file=out, flush=True)
        except (StopIteration, KeyboardInterrupt, EOFError):
            pass
    metrics = summarize(rows, labels, cohort)
    with target.with_suffix(".json").open("x", encoding="utf8") as out:
        json.dump(dict(header=header, metrics=metrics), out, indent=2)
    print(target.name, json.dumps(metrics))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("build", "check", "human", "score"))
    parser.add_argument("filename", nargs="?")
    args = parser.parse_args()
    if (args.mode == "score") != bool(args.filename):
        parser.error("Specify a review filename only for score")
    try:
        main(args.mode, args.filename)
    except Exception as exc:
        raise SystemExit(f"Review failed ({type(exc).__name__})") from None
