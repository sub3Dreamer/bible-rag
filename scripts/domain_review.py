"""Local human review. Never print passage text or metadata."""
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
import re
import sqlite3

from app.rag.domain_metadata import DomainEntry, PassageRange, validate_catalog
from scripts.check_domain_catalog import CATALOG, DB_PATH, load_entries

WORK = CATALOG.parent / "reviews"


def parse_ranges(value):
    for part in value.split(","):
        match = re.fullmatch(r"([A-Z0-9]{3})\s*(\d+):(\d+)-(\d+)", part.strip())
        if not match:
            raise ValueError("범위 형식은 LUK 10:25-37 입니다.")
        book, chapter, start, end = match.groups()
        yield PassageRange(book_id=book, chapter=int(chapter),
                           start_verse=int(start), end_verse=int(end))


def form(entry):
    return dict(event_type=entry.event_type, title=entry.title, aliases=", ".join(entry.aliases),
                topics=", ".join(entry.topics), summary=entry.summary, source=entry.source,
                license=entry.license, passage_ranges=", ".join(
                    f"{r.book_id} {r.chapter}:{r.start_verse}-{r.end_verse}" for r in entry.passage_ranges))


def edit(entry, fields):
    if fields.keys() != form(entry).keys():
        raise ValueError("잘못된 편집 필드입니다.")
    values = entry.model_dump() | fields
    for key in ("aliases", "topics"):
        values[key] = tuple(fields[key].split(",")) if fields[key].strip() else ()
    values["passage_ranges"] = tuple(parse_ranges(fields["passage_ranges"]))
    return DomainEntry(**values)


def passage(entry, database):
    lines = []
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for r in entry.passage_ranges:
            lines.append(f"\n{r.book_id} {r.chapter}:{r.start_verse}-{r.end_verse}\n")
            rows = db.execute(
                "SELECT verse, text FROM verses WHERE translation_id='krv' AND book_id=? "
                "AND chapter=? AND verse BETWEEN ? AND ? ORDER BY verse",
                (r.book_id, r.chapter, r.start_verse - 1, min(2**63-1, r.end_verse + 1)))
            count = 0
            for n, text in rows:
                inside = r.start_verse <= n <= r.end_verse
                if inside:
                    if n != r.start_verse + count or not text or not text.strip():
                        raise ValueError("본문이 누락되거나 중복되었습니다.")
                    count += 1
                lines.append(f"{'' if inside else '[문맥] '}{n}  {text}")
            if count != r.end_verse - r.start_verse + 1:
                raise ValueError("본문 범위를 확인하세요.")
    return "\n".join(lines)


def digest(text):
    return sha256(text.encode()).hexdigest()


class Review:
    def __init__(self, source=CATALOG, database=DB_PATH, work=WORK):
        self.source, self.database, self.work = source, database, work
        raw = source.read_bytes()
        self.key = sha256(raw).hexdigest()
        entries = load_entries(raw)
        validate_catalog(entries, database)
        self.items = {e.event_id: e for e in entries}
        work.mkdir(parents=True, exist_ok=True)
        self.history = work / f"{self.key}.sqlite"
        self.proofs = {}
        with closing(sqlite3.connect(self.history)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS decisions (id TEXT, version INTEGER, "
                       "record TEXT NOT NULL, proof TEXT NOT NULL, saved TEXT NOT NULL, "
                       "PRIMARY KEY(id, version))")
            for key, version, record, proof in db.execute(
                    "SELECT id,version,record,proof FROM decisions ORDER BY version"):
                item = DomainEntry.model_validate_json(record)
                if key != item.event_id or version != item.version or version != self.items[key].version + 1:
                    raise ValueError("검토 이력이 일치하지 않습니다.")
                self.items[key] = item
                self.proofs[key] = proof

    def check_source(self):
        if sha256(self.source.read_bytes()).hexdigest() != self.key:
            raise ValueError("초안 파일이 바뀌었습니다. 다시 시작하세요.")

    def save(self, key, fields, status, shown, *, reconfirm=False):
        self.check_source()
        old = self.items[key]
        candidate = edit(old, fields)
        if status != "draft" and candidate != old:
            raise ValueError("수정 저장 후 본문을 다시 검토하세요.")
        if candidate.license != old.license:
            raise ValueError("본문 검토에서는 이용 조건을 변경할 수 없습니다.")
        if status == old.review_status and candidate == old and not (reconfirm and status == "reviewed"):
            raise ValueError("변경 사항이 없습니다.")
        new = DomainEntry(**(candidate.model_dump() | dict(review_status=status, version=old.version+1)))
        validate_catalog([new], self.database)
        proof = digest(passage(new, self.database))
        if status == "reviewed" and proof != digest(shown):
            raise ValueError("표시된 본문이 변경되었습니다. 다시 확인하세요.")
        with closing(sqlite3.connect(self.history)) as db, db:
            db.execute("INSERT INTO decisions VALUES (?,?,?,?,?)",
                       (key, new.version, new.model_dump_json(), proof, datetime.now(timezone.utc).isoformat()))
        self.items[key], self.proofs[key] = new, proof

    def export(self):
        self.check_source()
        catalog = validate_catalog(self.items.values(), self.database)
        if not catalog.reviewed:
            raise ValueError("승인한 항목이 없습니다.")
        for item in catalog.reviewed:
            if digest(passage(item, self.database)) != self.proofs.get(item.event_id):
                raise ValueError("본문이 변경되었습니다. 해당 항목을 재검토하세요.")
        with closing(sqlite3.connect(self.history)) as db:
            versions = dict(db.execute("SELECT id,MAX(version) FROM decisions GROUP BY id"))
            if any(self.items[k].version != v for k, v in versions.items()):
                raise ValueError("다른 창에서 변경되었습니다. 다시 시작하세요.")
        target = self.work / f"reviewed_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
        with target.open("x", encoding="utf8") as out:
            for item in catalog.reviewed:
                out.write(item.model_dump_json() + "\n")
        return target


def outstanding(review):
    """Only original tentative approvals and their unfinished edits."""
    from scripts.benchmark_events import EXPORT, FINGERPRINT, load_notes, LEVELS
    raw = EXPORT.read_bytes()
    notes = load_notes(review.key)
    if sha256(raw).hexdigest() != FINGERPRINT or notes.keys() != review.items.keys():
        raise ValueError("검토 기준본 불일치")
    return [old.event_id for old in load_entries(raw)
            if notes[old.event_id].level == LEVELS[2] and old.review_status == "reviewed"
            and (review.items[old.event_id] == old or review.items[old.event_id].review_status == "draft")]


if __name__ == "__main__":
    import argparse
    from scripts.domain_review_ui import launch
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rejected", action="store_true", help="반려 항목부터 검토")
    mode.add_argument("--recheck", action="store_true", help="초기 잠정 승인만 재검토")
    args = parser.parse_args()
    try:
        review = Review()
        keys = outstanding(review) if args.recheck else None
        if keys == []:
            print("재검토 대상 0건")
        else:
            launch(review, rejected=args.rejected, keys=keys)
    except (OSError, sqlite3.Error, ValueError, KeyError) as exc:
        raise SystemExit(f"검토 도구 시작 실패 ({type(exc).__name__})") from None
