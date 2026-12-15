import json
from unittest.mock import Mock

import pytest

from app.rag.service import BibleRAG
from app.rag.verse_selection import build_context, select_verses
from scripts.benchmark_generators import evaluate_selection, evidence_errors, summarize


CHUNK = dict(chunk_id="c1", book_id="X", book_name="가", chapter=2,
             start_verse=4, end_verse=5, text="4. private A\n5. private B")


def model(payload):
    llm = Mock()
    llm.invoke.return_value.content = json.dumps(payload)
    return llm


def test_mapping_across_chunks():
    second = dict(CHUNK, chunk_id="c2", chapter=3, text="가 3장 4-5절\n" + CHUNK["text"])
    selected = select_verses(model({"ids": [4, 1]}), "query", [CHUNK, second])
    assert [(v["chunk_id"], v["start_verse"], v["quote"]) for v in selected] == [
        ("c2", 5, "private B"), ("c1", 4, "private A")]


@pytest.mark.parametrize("payload", [
    {"ids": [1, 3]}, {"ids": [0]}, {"ids": [-1]}, {"ids": [1, 1]},
    {"ids": [True]}, {"ids": ["1"]}, {"ids": 1}, {"ids": [], "answer": "extra"}, [],
])
def test_reject_entire_invalid_selection(payload):
    with pytest.raises(ValueError):
        select_verses(model(payload), "query", [CHUNK])


@pytest.mark.parametrize("text", ["4. A", "5. B\n4. A", "4. A\n5. ", "가 3장 4-5절\n4. A\n5. B"])
def test_reject_broken_mapping(text):
    with pytest.raises(ValueError):
        build_context([dict(CHUNK, text=text)])


def test_empty_selection_and_empty_context():
    llm = model({"ids": []})
    assert select_verses(llm, "query", []) == []
    llm.invoke.assert_not_called()
    assert select_verses(llm, "query", [CHUNK]) == []


def test_verse_miss_despite_chunk_hit():
    rag = Mock()
    rag.generator.llm = model({"ids": [1]})
    item = dict(id="q1", question="private", answerable=True,
                relevant_groups=[[dict(book_id="X", chapter=2, start_verse=5, end_verse=5)]])
    row = evaluate_selection(rag, item, [CHUNK])
    assert "private" not in json.dumps(row)
    summary = summarize([row])
    assert summary["gold_full"] == 1
    assert summary["verse_metrics"]["hit"] == 0


def test_rejection_reasons_can_overlap():
    generation = dict(source_ids=[1, 2], evidence=[
        dict(source_id=1, quote="other"), dict(source_id=3, quote="private")])
    assert evidence_errors(generation, [CHUNK], BibleRAG.normalize_text) == [
        "missing_evidence", "quote_mismatch", "undeclared_source", "unknown_source"]
