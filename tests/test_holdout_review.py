import json
from types import SimpleNamespace

import pytest

from scripts import holdout_review as h


@pytest.fixture
def review(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "prior", lambda: ([], set()))
    monkeypatch.setattr(h, "passage", lambda entry, _: "sample " + str(entry.passage_ranges[0].chapter))
    lines = []
    for i in range(1, 31):
        group = h.GROUPS[(i-1)//6]
        label = f"TST {i}:1-2"
        if group == "multi":
            label += f",TST {i}:4-5"
        if group == "unanswerable":
            label = "not specified"
        lines.append(f"h{i:03}|{group}|{h.fingerprint(i)}|{label}")
    (tmp_path / "draft.psv").write_text("\n".join(lines), encoding="utf8")
    return h.Review(tmp_path)


def test_approval_requires_current_preview_and_saved_edit(review):
    row = review.rows[0]
    edited = row[:3] + ["TST 90:3-4"]
    with pytest.raises(ValueError):
        review.save(0, edited, "approved", "sample 1")
    review.save(0, edited, "pending", "")
    with pytest.raises(ValueError):
        review.save(0, edited, "approved", "sample 1")
    review.save(0, edited, "approved", "sample 90")
    assert h.Review(review.root).approved(edited)
    review.save(0, edited, "rejected", "")
    assert not review.approved(edited)
    with pytest.raises(ValueError):
        review.freeze()


def test_duplicate_question_and_prior_overlap(review):
    rows = review.rows.copy()
    rows[1] = [*rows[1][:2], rows[0][2] + "?", rows[0][3]]
    _, issues = h.validate(rows, ([], {("TST", 1, 1)}))
    assert issues["h001"] == ["prior_gold"]
    assert set(issues["h002"]) == {"prior_gold", "similar", "overlap"}


def test_freeze_does_not_export_source_text(review):
    for i, row in enumerate(review.rows):
        review.save(i, row, "approved", review.texts[row[0]])
    key = review.freeze()
    raw = review.target.read_text(encoding="utf8")
    data = json.loads(raw)
    assert "sample " not in raw
    assert key == h.fingerprint(data["payload"]) == data["sha256"]
    questions = data["payload"]["questions"]
    assert len(questions[18]["relevant_groups"][0]) == 2
    assert not questions[-1]["answerable"] and not questions[-1]["relevant_groups"]
    with pytest.raises(ValueError):
        review.freeze()
    with pytest.raises(ValueError):
        review.save(0, review.rows[0], "pending", "")


def test_concurrent_review_change(review):
    other = h.Review(review.root)
    review.save(0, review.rows[0], "pending", "")
    with pytest.raises(ValueError):
        other.save(1, other.rows[1], "pending", "")


def test_duplicate_range_in_multi(review):
    row = review.rows[18]
    with pytest.raises(ValueError):
        review.save(18, row[:3] + ["TST 19:1-2"], "pending", "")


def test_ui_auto_advance(review):
    tk = pytest.importorskip("tkinter")
    from scripts.holdout_review_ui import Window
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    root.withdraw()
    try:
        window = Window(root, review)
        window.save("approved")
        assert window.index == 1 and review.approved(review.rows[0])
    finally:
        root.destroy()


def test_evaluation_requires_exact_frozen_content(review):
    with pytest.raises(ValueError):
        h.load_frozen(review.root)
    for i, row in enumerate(review.rows):
        review.save(i, row, "approved", review.texts[row[0]])
    review.freeze()
    data = h.load_frozen(review.root)
    data["payload"]["questions"][0]["question"] = "changed"
    data["sha256"] = h.fingerprint(data["payload"])
    review.target.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError):
        h.load_frozen(review.root)


def test_second_run_is_refused(tmp_path):
    from scripts.evaluate_holdout import claim
    claim(tmp_path, "first")
    with pytest.raises(FileExistsError):
        claim(tmp_path, "second")
    assert "first" in (tmp_path / "started.json").read_text()
