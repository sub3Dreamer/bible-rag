import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.rag.service import BibleRAG
from app.rag.generator import BibleGenerator, QWEN3_MODELS
from scripts.benchmark_generators import evaluate_one, summarize


def test_service_and_reference_defaults():
    from app.rag.query_expansion import MODEL
    from scripts.compare_web import COMPARISON_MODEL
    assert BibleGenerator().llm.model == COMPARISON_MODEL == MODEL == "qwen3.5:9b"


@pytest.mark.parametrize("model", QWEN3_MODELS)
def test_qwen3_json_generation(model):
    llm = BibleGenerator(model).llm
    assert llm.model == model
    assert llm.reasoning is False
    assert llm.num_ctx == 4096
    assert llm.format == "json" and llm.temperature == 0
    assert llm.base_url == "http://127.0.0.1:11434"


@pytest.mark.parametrize("ids,quote,status", [
    ([1], "example", "accepted"),
    ([1], "missing", "rejected_evidence"),
    ([], None, "no_sources"),
    ([True], "example", "invalid_schema"),
])
def test_compare_outcomes(monkeypatch, ids, quote, status):
    monkeypatch.setattr("app.rag.service.HybridRetriever", Mock())
    rag = BibleRAG()
    payload = dict(answer="private answer", source_ids=ids,
                   evidence=[dict(source_id=1, quote=quote)] if quote else [])
    rag.generator.chain = Mock()
    rag.generator.chain.invoke.return_value = SimpleNamespace(content=json.dumps(payload))
    span = dict(book_id="X", chapter=1, start_verse=1, end_verse=5)
    item = dict(id="q001", answerable=True, question="private query", relevant_groups=[[span]])
    row = evaluate_one(rag, item, [dict(span, chunk_id="x", text="example")])
    assert row["status"] == status
    assert row["gold"]["hit"] == int(status == "accepted")
    assert "private" not in json.dumps(row)
    assert "example" not in json.dumps(row)
    assert summarize([row])["answerable"] == {status: 1}
    rag.retriever.search.assert_not_called()
