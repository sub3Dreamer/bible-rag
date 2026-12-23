from types import SimpleNamespace
from unittest.mock import Mock

from scripts.benchmark_ablation import Path, context, contexts, retrieval


def row(n):
    return dict(chunk_id=str(n), book_id="TST", chapter=1, start_verse=n, end_verse=n,
                text="hidden", translation_id="krv")


def question():
    return dict(id="test", question="hidden query", category="sample", answerable=True,
                relevant_verses=[dict(book_id="TST", chapter=1, start_verse=6, end_verse=6)])


def test_candidate_recall_is_distinct_from_top5():
    engine = Mock()
    engine.search.return_value = [row(i) for i in range(1, 7)]
    first, result = retrieval(Path("baseline", {"baseline": engine}, None), [question()])
    assert result["candidate_recall"] == 1
    assert result["summary"]["hit"] == 0
    assert len(first["test"]) == 5
    assert result["changed_ids"] == []
    assert "hidden" not in str(result)


def test_missing_metadata_never_uses_fallback():
    mapping = SimpleNamespace(match=lambda _: None, by_id={})
    assert Path("metadata", {}, mapping).search("sample") == ([], [], "missing")


def test_fixed_ce_uses_only_first_ten_and_protects_route():
    model = Mock()
    model.predict.return_value = list(range(10))
    fixed = Mock()
    fixed.hybrid.model = model
    fixed.classify.return_value.strategy = "hybrid"
    big = Mock()
    big.search.return_value = [row(n) for n in range(1, 51)]
    path = Path("fixed", dict(fixed=fixed, bigram=big), None)
    pool, hits, _ = path.search("q")
    assert len(pool) == 50 and hits[0]["chunk_id"] == "10"
    fixed.classify.return_value.strategy = "sqlite"
    fixed.execute.return_value = ("sqlite", [row(1)])
    assert path.search("q")[1] == [row(1)]
    assert model.predict.call_count == 1


def test_budget_and_generation_deduplication():
    builder = Mock()
    builder.build.return_value = ([row(6)], 23)
    inputs = {}
    result = contexts("weighted", {"test": [row(6)]}, [question()], builder,
                      SimpleNamespace(match=lambda _: None), inputs)
    assert len(inputs) == 1
    assert set(result) == {"top5", "parent", "event"}
    assert all(c.args[-1] == 2048 for c in builder.build.call_args_list)
    assert "hidden" not in str(result)


def test_restore_failure_does_not_use_unverified_partial_context(monkeypatch):
    from app.rag.event_context import EventContext
    monkeypatch.setattr("scripts.benchmark_ablation.restore_event",
                        lambda *a, **kw: EventContext("over_budget", [], 2500))
    mapping = SimpleNamespace(by_id={"key": ()}, ranges={"key": ()})
    assert context([row(1)], "event", Mock(), mapping, "key") == ([], 2500, "over_budget")


def test_held_out_labels_do_not_mutate_catalog():
    from scripts.check_ablation_controls import control
    from scripts.compare_web import ComparisonIndex
    mapping = object.__new__(ComparisonIndex)
    mapping.labels = {"a": ("Example", "Alias")}
    mapping.names = {"example": {"a"}, "alias": {"a"}}
    mapping.ambiguous = set()
    before = dict(mapping.names)
    result = control(mapping)
    assert result["removed"] == {"total": 3, "wrong": 0}
    assert mapping.names == before


def test_context_cache_separates_distinct_questions():
    builder = Mock()
    builder.build.return_value = ([row(6)], 23)
    inputs = {}
    contexts("baseline", {"test": [], "other": []}, [question(), dict(question(), id="other")],
             builder, SimpleNamespace(match=lambda _: None), inputs)
    assert len(inputs) == 2
