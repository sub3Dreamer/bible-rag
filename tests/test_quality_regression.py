import pytest

from scripts.check_quality_regression import changes


def test_pair_by_id_independent_of_execution_order_and_latency():
    rows = [dict(id="a", elapsed_ms=1), dict(id="b")]
    assert not any(changes(rows, [rows[1], dict(id="a", elapsed_ms=2)]).values())


@pytest.mark.parametrize("ids", [["a"], ["a", "a"], ["a", "b", "b"], ["a", "c"]])
def test_reject_unpaired_rows(ids):
    with pytest.raises(ValueError):
        changes([dict(id="a"), dict(id="b")], [dict(id=i) for i in ids])


def test_equal_totals_do_not_hide_swapped_answers_or_rank_drift():
    previous = [dict(id="a", status="accepted", retrieval_ids=[1, 2], verdict={"ok": True}),
                dict(id="b", status="abstained")]
    current = [dict(id="b", status="accepted", verdict={"ok": True}),
               dict(id="a", status="abstained", retrieval_ids=[2, 1])]
    delta = changes(previous, current)
    assert delta["status"] == delta["verdict"] == ["a", "b"]
    assert delta["retrieval_ids"] == ["a"]
