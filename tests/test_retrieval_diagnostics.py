import json
import pytest

from app.rag.retrieval_diagnostics import diagnose, measure
from scripts import retrieval_evaluation_common as common
from scripts.evaluate_retriever_comparison import compare, DEPTHS


def passage(i):
    return dict(chunk_id=str(i), book_id="X", chapter=1, start_verse=i,
                end_verse=i, text="SECRET")


def items(ids):
    return [passage(i) for i in ids]


GOLD = {"relevant_groups": [items([9])]}


@pytest.mark.parametrize("dense,bm25,status", [
    ([], [], "candidate_miss"),
    ([9], [], "maintained"),
    ([], [9], "maintained"),
    ([1, 2, 3, 4, 9], [1, 2, 3, 4, 5, 6], "maintained"),
    ([1, 2, 3, 4, 9, 5], [5, 1, 2, 3, 4], "fusion_loss"),
    ([1, 2, 3, 4, 5, 9], [6, 7, 8, 10, 11, 9], "fusion_gain"),
    ([1, 2, 3, 4, 5, 9], [], "candidate_hit_top5_miss"),
])
def test_status(dense, bm25, status):
    row = diagnose(items(dense), items(bm25), GOLD, 10)
    assert row["status"] == status
    assert row["fused_union"]["returned"] == len(set(dense + bm25))
    if status == "fusion_loss":
        assert row["rank_change"] == 1
    if status == "candidate_miss":
        assert row["rank_change"] is None


def test_depth_and_partial():
    gold = {"relevant_verses": items([1, 9])}
    dense = items([1, 2, 3, 4, 5, 9])
    assert diagnose(dense, [], GOLD, 5)["dense"]["first_rank"] is None
    assert diagnose(dense, [], GOLD, 10)["dense"]["first_rank"] == 6
    row = diagnose(dense, [], gold, 10)
    assert row["full_coverage_lost"]
    assert row["hybrid_top5"]["verse_recall"] == .5
    assert row["hybrid_top5"]["first_rank"] == 1


def test_no_cross_group_credit():
    gold = {"relevant_groups": [items([1, 2]), items([3, 4])]}
    assert not measure(items([1, 4]), gold)["full_coverage"]
    assert measure(items([3, 4]), gold)["full_coverage"]


def test_filter(monkeypatch):
    rows = [dict(split=s, answerable=a) for s in ("test", "dev") for a in (True, False)]
    monkeypatch.setattr(common, "load_jsonl", lambda _: rows)
    assert common.load_evaluation_questions("dev") == ([rows[2]], 1)


class Fake:
    def __init__(self):
        self.calls = []

    def search(self, question, translation_id, k):
        self.calls.append(k)
        return items(range(1, k+1))


@pytest.mark.parametrize("independent", [True, False])
def test_compare(independent):
    d, b = Fake(), Fake()
    question = dict(id="q001", question="SECRET", category="test", translation_id="krv", **GOLD)
    report = compare(d, b, [question], 2, independent)
    assert "SECRET" not in json.dumps(report)
    prefix = report["prefix_evaluation"]
    assert not any(prefix["top5_mismatch_ids"].values())
    assert tuple(prefix["summary"]) == DEPTHS
    assert d.calls == b.calls
    assert d.calls.count(100) == (7 if independent else 1)
    assert d.calls[:6] == [5]*3 + [50]*3
    assert report["independent_search"][5]["hybrid"]["summary"]["count"] == 2
    assert prefix["questions"]["q001"][50]["fused_union"]["first_rank"] == 9
