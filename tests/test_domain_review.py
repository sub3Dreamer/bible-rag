from contextlib import closing
import json
import sqlite3

import pytest

from scripts.domain_review import Review, edit, form, passage, load_entries


@pytest.fixture
def session(tmp_path):
    db = tmp_path / "krv.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE verses(translation_id, book_id, chapter, verse, text)")
        conn.executemany("INSERT INTO verses VALUES ('krv','TST',12,?,?)",
                         [(n, f"synthetic-{n}") for n in range(1, 6)])
        conn.execute("INSERT INTO verses VALUES ('other','TST',12,2,'excluded')")
    src = tmp_path / "sample.jsonl"
    rows = [dict(event_id=k, event_type="event", title=k, aliases=[], topics=[], summary="test",
                 source="fixture", license="공개 조건 미확인", review_status="draft", version=1,
                 passage_ranges=[dict(book_id="TST", chapter=12, start_verse=2, end_verse=3)])
            for k in ("a", "b")]
    src.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
    return Review(src, db, tmp_path / "work")


def reopen(r):
    return Review(r.source, r.database, r.work)


def decide(r, status, **changes):
    item = r.items["a"]
    r.save("a", form(item) | changes, status, passage(item, r.database))


def test_history_export_and_reopen(session):
    src = session.source.read_bytes()
    item = session.items["a"]
    assert edit(item, form(item)) == item
    view = passage(item, session.database)
    assert view.count("[문맥]") == 2 and "excluded" not in view and "synthetic-5" not in view
    decide(session, "draft", title="edited",
           passage_ranges="TST12:1-2, TST 12:4-5")
    assert len(session.items["a"].passage_ranges) == 2
    decide(session, "reviewed")
    resumed = reopen(session)
    assert resumed.items["a"].version == 3
    out = resumed.export().read_bytes()
    assert load_entries(out) == [resumed.items["a"]]
    assert resumed.items["a"].license == "공개 조건 미확인"
    assert b"synthetic" not in out and b"synthetic" not in resumed.history.read_bytes()
    decide(resumed, "rejected")
    with pytest.raises(ValueError):
        resumed.export()
    decide(resumed, "draft")
    assert reopen(resumed).items["a"].review_status == "draft"
    assert session.source.read_bytes() == src


def test_approval_guards(session):
    with pytest.raises(ValueError, match="이용 조건"):
        decide(session, "draft", license="internal")
    with pytest.raises(ValueError, match="수정 저장"):
        decide(session, "reviewed", title="edited")
    decide(session, "draft", title="edited")
    with pytest.raises(ValueError, match="표시된"):
        session.save("a", form(session.items["a"]), "reviewed", "stale")
    decide(session, "reviewed")
    with closing(sqlite3.connect(session.database)) as db, db:
        db.execute("UPDATE verses SET text='changed' WHERE verse=3")
    with pytest.raises(ValueError, match="본문"):
        session.export()


@pytest.mark.parametrize("invalid", ["TST 12:3-1", "TST 12:1-7", "TST 12:1-2,TST 12:2-3", ""])
def test_invalid_ranges(session, invalid):
    with pytest.raises(ValueError):
        decide(session, "draft", passage_ranges=invalid)
    assert reopen(session).items["a"].version == 1


def test_concurrent_edit_and_changed_source(session):
    other = reopen(session)
    decide(session, "draft", title="edited")
    with pytest.raises(sqlite3.IntegrityError):
        decide(other, "rejected")
    session.source.write_bytes(session.source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="초안"):
        decide(session, "reviewed")


def test_rejected_correction_reenters_web_only_after_approval(session):
    from types import SimpleNamespace
    from scripts.compare_web import current_mappings
    from scripts.domain_review_notes import LEVELS

    chunks = [dict(chunk_id="c", translation_id="krv", book_id="TST", chapter=12,
                   start_verse=1, end_verse=5)]
    notes = {k: SimpleNamespace(level=LEVELS[1]) for k in session.items}
    def indices():
        return current_mappings(reopen(session), chunks, notes, [])

    decide(session, "rejected")
    assert indices()[True].match("a") is None
    decide(session, "draft", title="new name", summary="new explanation")
    assert indices()[True].match("new name") is None
    decide(session, "reviewed")
    for index in indices().values():
        assert index.match("new name") == "a"
        assert index.match("a") is None
    assert load_entries(session.export().read_bytes())[0].summary == "new explanation"


def test_v1_report_matches_catalog(tmp_path):
    from collections import Counter
    from scripts.check_domain_catalog import CATALOG
    from scripts.domain_review_notes import LEVELS, SOURCE_HASH, load_notes, suggested_edit
    from hashlib import sha256

    raw = CATALOG.read_bytes().replace(b"\r\n", b"\n")
    assert sha256(raw).hexdigest() == SOURCE_HASH
    entries = load_entries(raw)
    notes = load_notes(SOURCE_HASH)
    assert notes.keys() == {e.event_id for e in entries}
    assert Counter(n.level for n in notes.values()) == dict(zip(LEVELS, (3, 14, 61)))
    for entry in entries:
        changes = suggested_edit(entry, notes)
        assert bool(changes) == (notes[entry.event_id].level == "수정 권고")
        if changes:
            assert edit(entry, form(entry) | changes) != entry
    assert not load_notes("unrelated")
    report = tmp_path / "report.md"
    assert not load_notes(SOURCE_HASH, report)
    report.write_text("changed")
    assert not load_notes(SOURCE_HASH, report)


def test_hidden_window(session, monkeypatch):
    tk = pytest.importorskip("tkinter")
    from scripts.domain_review_ui import Window, messagebox
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    root.withdraw()
    try:
        monkeypatch.setattr(messagebox, "askyesno", lambda *args: True)
        monkeypatch.setattr(messagebox, "showerror", lambda *args: pytest.fail("Unexpected error"))
        window = Window(root, session)
        assert window.fields() == form(session.items["a"])
        assert window.inputs["license"].instate(["readonly"])
        assert window.inputs["license"].get() == "공개 조건 미확인"
        window.save("reviewed")
        assert session.items["a"].review_status == "reviewed"
        assert window.inputs["license"].get() == "공개 조건 미확인"
        assert window.index == 1
        assert window.fields() == form(session.items["b"])
        window.save("rejected")
        assert window.index == 1
        assert [e.review_status for e in reopen(session).items.values()] == ["reviewed", "rejected"]
        window.move(0)
        window.next_rejected()
        assert window.index == 1
        window.inputs["summary"].insert("end", " correction")
        window.save("draft")
        assert reopen(session).items["b"].summary.endswith(" correction")
        window.move(0)
        window.save("draft")
        window.move(1)
        window.save("reviewed")
        assert window.index == 0
        notices = []
        monkeypatch.setattr(messagebox, "showinfo", lambda title, text: notices.append(title))
        window.save("reviewed")
        assert window.index == 0
        assert notices == ["검토 완료"]
    finally:
        root.destroy()


def test_review_note_preview(session, monkeypatch):
    tk = pytest.importorskip("tkinter")
    from scripts import domain_review_ui as ui
    from scripts.domain_review_notes import Note, EDITS
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    root.withdraw()
    try:
        monkeypatch.setattr(ui, "load_notes", lambda _: {
            "a": Note("잠정 적합", "first"), "b": Note("수정 권고", "second")})
        monkeypatch.setitem(EDITS, "b", {"summary": "proposed"})
        monkeypatch.setattr(ui.messagebox, "askyesno", lambda *_: True)
        monkeypatch.setattr(ui.messagebox, "showwarning", lambda *_: None)
        monkeypatch.setattr(ui.messagebox, "showerror", lambda *_: pytest.fail("Unexpected error"))
        window = ui.Window(root, session)
        assert window.keys == ["b", "a"]
        assert window.reason.get("1.0", "end-1c") == "second"
        window.inputs["summary"].insert("end", "manual")
        window.apply_edit()
        assert window.fields()["summary"].endswith("manual")
        window.refresh()
        window.apply_button.invoke()
        assert window.fields()["summary"] == "proposed"
        window.save("reviewed")
        assert reopen(session).items["b"].version == 1
        window.save("draft")
        assert window.apply_button.instate(["disabled"])
        assert reopen(session).items["b"].summary == "proposed"
        window.save("reviewed")
        assert window.fields()["title"] == "a"
        assert window.reason.get("1.0", "end-1c") == "first"
        assert reopen(session).items["b"].review_status == "reviewed"
    finally:
        root.destroy()


def test_explicit_reconfirmation(session):
    decide(session, "reviewed")
    old = session.items["a"]
    with pytest.raises(ValueError):
        decide(session, "reviewed")
    with pytest.raises(ValueError):
        session.save("a", form(old), "reviewed", "wrong", reconfirm=True)
    session.save("a", form(old), "reviewed", passage(old, session.database), reconfirm=True)
    assert reopen(session).items["a"] == old.model_copy(update={"version": old.version + 1})
    assert session.items["b"].review_status == "draft"
