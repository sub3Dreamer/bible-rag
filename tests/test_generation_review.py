import hashlib
import io
import json

import pytest

from scripts import generation_review as gr


def test_kappa_and_confusion():
    score = gr.agreement([(True, True), (True, False), (False, False), (False, False)])
    assert score == dict(n=4, tp=1, tn=2, fp=0, fn=1, agreement=.75, kappa=.5)


@pytest.mark.parametrize("pairs", [[], [(True, True)], [(False, False)]])
def test_undefined_kappa(pairs):
    assert gr.agreement(pairs)["kappa"] is None


def test_review_blind_and_skip(monkeypatch, capsys):
    session = gr.Session()
    row = dict(id="q", status="accepted", verdict="hidden")
    session.capture([({"id": "q", "question": "query"}, [{"text": "context"}])],
                    [(row, dict(answer="synthetic", quotes=["sample"]))])
    inputs = iter(["invalid", "y", "n", "y", "n", "s"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    assert session.prompt(row) == dict(should_answer=True, relevant=False, supported=True, complete=False)
    assert session.prompt(row) is None
    assert "hidden" not in capsys.readouterr().out


def test_abstention_has_no_quality_labels(monkeypatch):
    session = gr.Session()
    session.capture([({"id": "q", "question": "query"}, [])], [])
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert session.prompt(dict(id="q", status="no_sources")) == {"should_answer": False}


def test_noninteractive_block(monkeypatch):
    monkeypatch.setattr(gr.sys, "stdin", io.StringIO())
    with pytest.raises(ValueError, match="terminal"):
        gr.main("human")


@pytest.mark.parametrize("error", ["duplicate", "digest", "type", "missing", None])
def test_resume_scoring(tmp_path, monkeypatch, error):
    monkeypatch.setattr(gr, "RESULTS", tmp_path)
    name = gr.CONDITIONS[0]
    cohort = {"q": dict(answerable=True, baseline_status=dict.fromkeys(gr.CONDITIONS, "no_sources"))}
    verdict = dict.fromkeys(gr.FIELDS, True)
    row = dict(id="q", answerable=True, verdict=verdict, status="accepted")
    results = {key: dict(rows=[row]) for key in gr.CONDITIONS}
    source = tmp_path / "generators_dev_20261215_120000_000001.json"
    source.write_text(json.dumps(dict(results=results, dataset_sha256=gr.BASE_HASH)), encoding="utf8")
    header = dict(source=source.name, sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  rubric=gr.RUBRIC, dataset_sha256=gr.BASE_HASH)
    label = dict(verdict, should_answer=False, relevant=False)
    if error == "digest":
        header["sha256"] = "other"
    if error == "type":
        label["complete"] = 1
    if error == "missing":
        del label["supported"]
    entry = dict(condition=name, id="q", label=label)
    log = source.with_suffix(".review.jsonl")
    log.write_text(json.dumps(header) + "\n" + (json.dumps(entry) + "\n") * (2 if error == "duplicate" else 1),
                   encoding="utf8")
    if error:
        with pytest.raises(ValueError):
            gr.replay(log.name, cohort)
    else:
        scores = gr.replay(log.name, cohort)
        assert scores[name]["decision"]["fp"] == scores[name]["relevant"]["fp"] == 1
        assert scores[name]["changed_status"] == 1
        assert scores[gr.CONDITIONS[1]]["complete"]["n"] == 0


def test_duplicate_cases_rejected():
    row = dict(id="q", answerable=True)
    with pytest.raises(ValueError, match="Duplicate"):
        gr.index_rows({key: dict(rows=[row, row]) for key in gr.CONDITIONS}, {"q": row})


def test_sample_balanced_distinct_and_reproducible():
    rows = {}
    for group, size in gr.QUOTAS.items():
        for i in range(size):
            for model in gr.CONDITIONS:
                mismatch = group == "disagreement"
                rows[model, f"{group}{i}"] = dict(
                    answerable=group != "unanswerable", context_gold="miss" if mismatch else group,
                    verdict=dict.fromkeys(gr.FIELDS, True), gold=dict(hit=1),
                    verse_gold=dict(hit=int(not mismatch)))
    selected = gr.sample_keys(rows)
    assert selected == gr.sample_keys(dict(reversed(list(rows.items()))))
    assert gr.Counter(selected.values()) == gr.QUOTAS
    assert len({q for _, q in selected}) == 20
    assert gr.Counter(m for m, _ in selected) == dict.fromkeys(gr.CONDITIONS, 5)


def test_impossible_sample_rejected():
    with pytest.raises(ValueError, match="balanced"):
        gr.sample_keys({})


def test_resume_uses_only_missing_keys_and_new_answers(tmp_path, monkeypatch):
    monkeypatch.setattr(gr, "RESULTS", tmp_path)
    cohort = {"q": dict(answerable=True, baseline_status=dict.fromkeys(gr.CONDITIONS, "no_sources"))}

    def create_log(number, status, **extra):
        source = tmp_path / f"generators_dev_20261215_120000_{number:06d}.json"
        row = dict(id="q", answerable=True, status=status)
        results = {name: dict(rows=[row]) for name in gr.CONDITIONS}
        source.write_text(json.dumps(dict(results=results, dataset_sha256=gr.BASE_HASH)), encoding="utf8")
        header = dict(source=source.name, sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      rubric=gr.RUBRIC, dataset_sha256=gr.BASE_HASH, **extra)
        log = source.with_suffix(".review.jsonl")
        log.write_text(json.dumps(header) + "\n", encoding="utf8")
        return log

    first = create_log(1, "no_sources")
    with first.open("a", encoding="utf8") as out:
        print(json.dumps(dict(condition=gr.CONDITIONS[1], id="q", label=dict(should_answer=False))), file=out)
    keys, digest = gr.remaining(first.name, cohort)
    assert keys == [(name, "q") for name in gr.CONDITIONS if name != gr.CONDITIONS[1]]
    second = create_log(2, "accepted", parent=first.name, parent_sha256=digest, remaining=keys)
    rows, labels = gr.read_review(second.name, cohort)
    assert list(rows) == keys and not labels
    assert all(row["status"] == "accepted" for row in rows.values())
    assert gr.replay(second.name, cohort)[gr.CONDITIONS[1]]["cases"] == 0
    altered = create_log(3, "accepted", parent=first.name, parent_sha256=digest, remaining=keys[::-1])
    with pytest.raises(ValueError, match="Changed review"):
        gr.replay(altered.name, cohort)
    with first.open("a", encoding="utf8") as out:
        out.write(json.dumps(dict(condition=gr.CONDITIONS[0], id="q", label=dict(should_answer=True))))
    with pytest.raises(ValueError, match="Changed review"):
        gr.replay(second.name, cohort)


def test_resume_complete_review(monkeypatch):
    monkeypatch.setattr(gr, "read_review", lambda *args: ({"key": {}}, {"key": {}}))
    with pytest.raises(ValueError, match="complete"):
        gr.remaining("done", {})


def test_explicit_correction_only():
    labels = {("m", q): dict(supported=False, complete=True) for q in ("a", "b")}
    edit = dict(condition="m", id="a", field="complete", original=True, corrected=False)
    record = dict(source="log", sha256="hash", corrections=[edit])
    with pytest.raises(ValueError):
        gr.apply_corrections(labels, record, "log", "other")
    gr.apply_corrections(labels, record, "log", "hash")
    assert labels["m", "a"] == dict(supported=False, complete=False)
    assert labels["m", "b"]["complete"] is True
    with pytest.raises(ValueError):
        gr.apply_corrections(labels, record, "log", "hash")
