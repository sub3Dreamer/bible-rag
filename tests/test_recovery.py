import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.rag.graph import BibleRAGGraph
from app.rag.service import BibleRAG
from scripts.benchmark_recovery import TARGETS, evaluate, summarize


def reply(content):
    return SimpleNamespace(content=content)


SELECT = reply('{"ids":[1]}')
PASS = reply('{"sufficient":true,"ids":[1]}')
BLOCK = reply('{"sufficient":false,"ids":[]}')


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setattr("app.rag.service.HybridRetriever", Mock())
    monkeypatch.setattr("app.rag.service.BibleGenerator", Mock())
    rag = BibleRAG()
    rag.retriever.search.return_value = [
        dict(chunk_id="a", text="1. unrelated", book_id="X", chapter=1, start_verse=1, end_verse=1),
        dict(chunk_id="b", text="2. exact", book_id="X", chapter=1, start_verse=2, end_verse=2),
    ]
    rag.generator.generate.return_value = dict(
        answer="unsafe draft", source_ids=[2], evidence=[dict(source_id=2, quote="invented")])
    return rag


def test_replaces_draft_and_maps_original_id(service):
    service.generator.llm.invoke.side_effect = [SELECT, PASS]
    service.validate_evidence = Mock(wraps=service.validate_evidence)
    result = BibleRAGGraph(service, recover_quotes=True).ask("query")
    assert result["answer"] == "exact"
    assert [s["chunk_id"] for s in result["sources"]] == ["b"]
    assert len(result["retrieved_chunks"]) == 2
    assert service.validate_evidence.call_count == 2
    assert service.validate_evidence.call_args.args[0]["source_ids"] == [2]
    assert "unrelated" not in str(service.generator.llm.invoke.call_args_list)
    assert "unsafe draft" not in str(result)
    service.generator.generate.assert_called_once()


@pytest.mark.parametrize("outputs", [
    [reply("bad")], [reply(None)], [reply('{"ids":[]}')], [reply('{"ids":[2]}')],
    [SELECT, BLOCK], [SELECT, reply("{}")],
])
def test_fail_closed_without_loop(service, outputs):
    service.generator.llm.invoke.side_effect = outputs
    result = BibleRAGGraph(service, recover_quotes=True).ask("query")
    assert result == service.abstain("query", service.retriever.search.return_value)
    assert service.generator.llm.invoke.call_count == len(outputs)


@pytest.mark.parametrize("ids,evidence", [
    ([], []), ([2], []), ([1], [(2, "missing")]), ([3], [(3, "missing")]),
    ([1, 2], [(1, "missing")]), ([2], [(2, "exact")]),
])
def test_only_quote_mismatch(service, ids, evidence):
    service.generator.generate.return_value.update(
        source_ids=ids, evidence=[dict(source_id=i, quote=q) for i, q in evidence])
    BibleRAGGraph(service, recover_quotes=True).ask("query")
    service.generator.llm.invoke.assert_not_called()


def test_disabled_by_default(service):
    assert not BibleRAGGraph(service).ask("query")["sources"]
    service.generator.llm.invoke.assert_not_called()


def test_preblocked(service):
    service.generator.llm.invoke.side_effect = [BLOCK]
    graph = BibleRAGGraph(service, recover_quotes=True, check_evidence=True)
    assert not graph.ask("query")["sources"]
    service.generator.generate.assert_not_called()
    service.generator.llm.invoke.assert_called_once()


def test_reverification_failure(service):
    service.generator.llm.invoke.side_effect = [SELECT, PASS]
    service.validate_evidence = Mock(return_value=set())
    assert not BibleRAGGraph(service, recover_quotes=True).ask("query")["sources"]
    assert service.validate_evidence.call_count == 2


def test_measure_selected_verse_and_gate_separately(service):
    service.generator.llm.invoke.side_effect = [SELECT, PASS]
    item = dict(id="q001", question="private", answerable=True, relevant_groups=[
        [dict(book_id="X", chapter=1, start_verse=2, end_verse=2)]])
    row = evaluate(service, item, service.retriever.search.return_value)
    assert all(s not in json.dumps(row) for s in ("private", "exact", "draft"))
    summary = summarize([row], dict.fromkeys(TARGETS, "insufficient"), {})
    assert summary["hits"] == summary["full"] == 1
    assert summary["recovered_after_gate"] == []
