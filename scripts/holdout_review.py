"""Review-only local holdout. No retrieval, generation or tuning."""
from collections import Counter
from difflib import SequenceMatcher
from hashlib import sha256
import json
import re
from types import SimpleNamespace

from app.rag.domain_metadata import name_key
from scripts.domain_review import DB_PATH, parse_ranges, passage
from scripts.evaluate_retriever_comparison import BASE_HASH, DATASET

ROOT = DATASET.parent / "holdout_v1"
GROUPS = ("alias", "description", "confusion", "multi", "unanswerable")
PLAN = dict(version="v1", baseline="baseline", challenger="auto", embedding="multilingual-e5-small",
            generator="qwen3.5:9b", model_id="56671c2ab938", temperature=0, top_k=5, candidate_k=50,
            rrf_k=10, event_weight=1.5, include_drafts=True, event_context=True, parent=False,
            budget=2048, repeats=3, generation_repeats=1, v3=BASE_HASH,
            catalog="5c5f921890d1b99a4c5a351e0932bff26741da70580c6417c7942a9bc63e108a",
            purpose="diagnostic_only", min_hit_or_full_gain=1, max_p95_ratio=1.2,
            no_regression=["hit", "mrr", "range_recall", "verse_recall", "full_coverage"],
            no_lost_hits=True, stable_ranks=True, max_unanswerable_answers=0,
            protected_ranks="dev direct_quote and reference_lookup", allow_retuning=False)


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def normalized(q):
    return re.sub(r"[^\w]", "", name_key(q))


def coordinates(ranges):
    return {(r["book_id"], r["chapter"], n) for r in ranges
            for n in range(r["start_verse"], r["end_verse"] + 1)}


def prior():
    if sha256(DATASET.read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError("기존 v3 해시 불일치")
    questions, seen = [], set()
    for path in (DATASET, DATASET.with_name("questions.jsonl")):
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            questions.append(normalized(item["question"]))
            for group in item.get("relevant_groups") or [item.get("relevant_verses", [])]:
                seen.update(coordinates(group))
    return questions, seen


def validate(rows, old, database=DB_PATH):
    past, verses = old
    texts, issues = {}, {}
    used, names = set(), list(past)
    for i, entry in enumerate(rows, 1):
        uid, group, question, label = entry
        if uid != f"h{i:03}" or group != GROUPS[(i-1)//6]:
            raise ValueError("문항 번호 또는 유형 오류")
        q = normalized(question)
        if not 8 <= len(q) <= 1000 or not label.strip():
            raise ValueError(f"{uid} 입력 확인")
        flags = []
        if any(SequenceMatcher(None, q, other).ratio() >= .82 for other in names):
            flags.append("similar")
        names.append(q)
        negative = group == "unanswerable"
        ranges = () if negative else tuple(parse_ranges(label))
        if len(ranges) != (0 if negative else 2 if group == "multi" else 1):
            raise ValueError(f"{uid} 근거 개수 확인")
        if any(r.chapter > 150 or r.end_verse > 176 for r in ranges):
            raise ValueError(f"{uid} 장절 확인")
        spans = coordinates([r.model_dump() for r in ranges])
        if len(spans) != sum(r.end_verse-r.start_verse+1 for r in ranges) or used & spans:
            flags.append("overlap")
        if verses & spans:
            flags.append("prior_gold")
        used.update(spans)
        try:
            texts[uid] = (passage(SimpleNamespace(passage_ranges=ranges), database)
                          if ranges else "답변 불가 사유를 검토하세요.\n" + label)
        except ValueError:
            flags.append("invalid_range")
            texts[uid] = "장절이 존재하지 않거나 일부가 누락되었습니다."
        if flags:
            issues[uid] = flags
    return texts, issues


def gold(row):
    uid, group, q, label = row
    positive = group != "unanswerable"
    return dict(id=uid, category=group, question=q, split="holdout", translation_id="krv",
                answerable=positive, relevant_groups=[[r.model_dump() for r in parse_ranges(label)]] if positive else [])


class Review:
    def __init__(self, root=ROOT, database=DB_PATH):
        self.root, self.database = root, database
        self.old = prior()
        self.source = root / "draft.psv"
        self.state = root / "review.json"
        self.target = root / "frozen.json"
        raw = self.source.read_bytes()
        self.seed = sha256(raw).hexdigest()
        rows = [line.split("|") for line in raw.decode("utf-8-sig").splitlines()]
        self.decisions = {}
        self.revision = self.state.read_bytes() if self.state.exists() else None
        if self.revision:
            data = json.loads(self.revision)
            if data["seed"] != self.seed:
                raise ValueError("초안 변경 감지")
            rows, self.decisions = data["rows"], data["decisions"]
        self.rows = rows
        self.texts, self.issues = self.audit(rows)

    def audit(self, rows):
        if len(rows) != 30:
            raise ValueError("30개 문항 필요")
        return validate(rows, self.old, self.database)

    def guard(self):
        if self.target.exists():
            raise ValueError("이미 고정된 버전입니다.")
        current = self.state.read_bytes() if self.state.exists() else None
        if current != self.revision or sha256(self.source.read_bytes()).hexdigest() != self.seed:
            raise ValueError("다른 창에서 변경되었습니다. 다시 실행하세요.")

    def save(self, index, row, status, shown):
        self.guard()
        if status not in ("approved", "pending", "rejected") or row[:2] != self.rows[index][:2]:
            raise ValueError("결정 또는 번호 오류")
        updated = self.rows.copy()
        updated[index] = row
        texts, issues = self.audit(updated)
        uid = row[0]
        if status == "approved" and (uid in issues or shown != texts[uid] or row != self.rows[index]):
            raise ValueError("수정 저장 후 표시된 본문과 중복 검사를 확인하세요.")
        decisions = dict(self.decisions)
        decisions[uid] = dict(status=status, proof=fingerprint([row, texts[uid]]))
        raw = json.dumps(dict(seed=self.seed, rows=updated, decisions=decisions), ensure_ascii=False).encode()
        tmp = self.state.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(self.state)
        self.rows, self.texts, self.issues, self.decisions, self.revision = updated, texts, issues, decisions, raw

    def approved(self, row):
        uid = row[0]
        return self.decisions.get(uid) == dict(status="approved", proof=fingerprint([row, self.texts[uid]]))

    def payload(self):
        return dict(seed=self.seed, plan=PLAN, questions=list(map(gold, self.rows)), review=self.decisions)

    def freeze(self):
        self.guard()
        self.old = prior()
        self.texts, self.issues = self.audit(self.rows)
        if self.issues or not all(map(self.approved, self.rows)):
            raise ValueError("모든 문항의 중복 해소 및 본문 승인 후 고정할 수 있습니다.")
        payload = self.payload()
        raw = json.dumps(dict(payload=payload, sha256=fingerprint(payload)), ensure_ascii=False).encode()
        with self.target.open("xb") as f:
            f.write(raw)
        return fingerprint(payload)


def load_frozen(root=ROOT):
    if not (root / "frozen.json").is_file():
        raise ValueError("검토 및 고정이 완료되지 않았습니다.")
    review = Review(root)
    saved = json.loads(review.target.read_text(encoding="utf8"))
    payload = review.payload()
    if (review.issues or not all(map(review.approved, review.rows))
            or saved["payload"] != payload or saved["sha256"] != fingerprint(payload)):
        raise ValueError("고정된 문항·설정·승인 근거가 변경되었습니다.")
    return saved


if __name__ == "__main__":
    try:
        review = Review()
    except Exception as exc:
        import traceback
        raise SystemExit((type(exc).__name__, [(x.name, x.lineno) for x in traceback.extract_tb(exc.__traceback__)])) from None
    print(Counter(row[1] for row in review.rows), review.issues, sum(map(review.approved, review.rows)),
          review.seed, review.target.exists())
