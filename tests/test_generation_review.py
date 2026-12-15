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
