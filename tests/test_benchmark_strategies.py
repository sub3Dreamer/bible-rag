import hashlib
import json

import pytest

from scripts import benchmark_strategies as strategies


def result(hit, full, mrr=.5, ms=10):
    search = dict(hit=hit, mrr=mrr, avg_search_ms=ms)
    context = dict(full_coverage=full, verse_recall=.8, avg_search_ms=1)
    return dict(search=dict(summary=search), contexts={"parent": dict(summary=context)})


def test_priority():
    rows = {"a": result(.8, .6), "b": result(.7, .9), "c": result(.8, .7, .4)}
    assert strategies.select(rows) == ("c", "parent")
    rows["d"] = result(.8, .7, .4, ms=5)
    assert strategies.select(rows) == ("d", "parent")


def test_frozen_report(monkeypatch, tmp_path):
    monkeypatch.setattr(strategies, "RESULTS", tmp_path)
    path = tmp_path / "dev.json"
    path.write_text(json.dumps(dict(split="dev", selection=["bigram", "parent"],
        budget=strategies.BUDGET, dataset_sha256=strategies.BASE_HASH,
        configs=strategies.CONFIGS, results={"bigram": result(.8, .6)})))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(strategies, "FROZEN", (path.name, digest))
    assert strategies.test_plan() == ("bigram", "parent")
    path.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        strategies.test_plan()
