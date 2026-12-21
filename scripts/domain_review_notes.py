"""Read the single approved v1 review report locally. No model calls."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1] / "docs/domain_review_v1_78.md"
REPORT_HASH = "71f46a5750a025b74714db3ba05cda5f203769364ab8a983c9da60d674f63e0a"
SOURCE_HASH = "369432368821d27027818096155ef69dec4feffd44d4f7eb016b04d453ec7eb4"
LEVELS = ("수정 권고", "확인 권고", "잠정 적합")

# Explicit editorial changes from the report. Never used by retrieval.
EDITS = {
    "return": {"title": "호세아의 회개 촉구", "aliases": "하나님께 돌아오라는 호세아의 권면"},
    "talents": {"summary": "주인이 돌아와 자신이 종들에게 맡긴 재산을 각자가 어떻게 관리했는지 확인한다."},
    "cross": {"summary": "예수가 골고다에서 십자가에 달리고 어머니와 사랑하는 제자에게 서로를 맡긴 뒤 죽음을 맞는다."},
}


@dataclass(frozen=True)
class Note:
    level: str
    reason: str


def load_notes(source_hash, report=REPORT):
    if source_hash != SOURCE_HASH:
        return {}
    try:
        text = report.read_text(encoding="utf8")
    except (OSError, UnicodeError):
        return {}
    if sha256(text.encode()).hexdigest() != REPORT_HASH:
        return {}
    notes = {}
    for line in text.splitlines():
        fields = [value.strip() for value in line.strip("|").split("|")]
        if len(fields) == 5 and fields[3] in LEVELS:
            key, _, _, level, reason = fields
            notes[key] = Note(level, reason)
    return notes


def suggested_edit(item, notes):
    note = notes.get(item.event_id)
    if item.version == 1 and item.review_status == "draft" and note and note.level == "수정 권고":
        return EDITS.get(item.event_id, {})
    return {}
