import json
from unittest.mock import Mock

import pytest

from scripts.answer_quality import grade, quality_summary, queue_review, review
from scripts.benchmark_generators import evaluate_one, evaluate_selection


SPAN = dict(book_id="X", chapter=1, start_verse=1, end_verse=2)
ITEM = dict(id="q", answerable=True, question="private query", relevant_groups=[[SPAN]])
CHUNK = dict(SPAN, chunk_id="c", text="1. private A\n2. private B")
PASS = dict(relevant=True, supported=True, complete=True)


@pytest.mark.parametrize("content", [
    "bad", "null", "[]", "{}", json.dumps(dict(PASS, supported=1)),
    json.dumps(dict(PASS, complete="true")), json.dumps(dict(PASS, reason="private")),
])
def test_reject_invalid_judge_output(content):
    assert grade(Mock(return_value={"message": {"content": content}}), {}) is None


def test_truncated_grade():
    api = Mock(return_value=dict(message=dict(content=json.dumps(PASS)), done_reason="length"))
    assert grade(api, {}) is None


@pytest.mark.parametrize("chunks,group", [
    ([CHUNK], "full"), ([dict(CHUNK, start_verse=2)], "partial"), ([], "miss"),
])
def test_context_and_blocked_answer(chunks, group):
    pending = []
    row = dict(answerable=True, status="rejected_evidence")
    queue_review(pending, row, ITEM, chunks, "", [])
    assert not pending
    assert quality_summary([row])["outcomes"][group] == {"rejected_evidence": 1}


def test_no_gold_for_unanswerable():
    pending = []
    row = dict(answerable=False, status="no_sources")
    queue_review(pending, row, dict(answerable=False), [], "", [])
    assert not pending
    assert quality_summary([row])["outcomes"]["unanswerable"] == {"no_sources": 1}


def test_judge_only_sees_selected_content_and_results_are_redacted():
    rag = Mock()
    rag.generator.llm.invoke.return_value.content = '{"ids":[1]}'
    pending = []
    row = evaluate_selection(rag, ITEM, [CHUNK], pending)
    api = Mock(return_value=dict(message=dict(content=json.dumps(dict(PASS, complete=False)))))
    review(api, pending)
    assert not pending
    path, request = api.call_args.args
    assert path == "/api/chat"
    payload = json.loads(request["messages"][1]["content"])
    assert payload == dict(question="private query", answer="private A", quotes=["private A"])
    assert "private" not in json.dumps(row)
    summary = quality_summary([row])
    assert summary["graded"] == summary["supported"] == 1
    assert summary["complete"] == summary["passed"] == 0


def test_invalid_generation_does_not_enter_queue():
    rag = Mock()
    rag.answer_from_chunks.side_effect = ValueError()
    pending = []
    row = evaluate_one(rag, ITEM, [CHUNK], pending)
    assert not pending
    assert row["status"] == "invalid_schema"


def test_disagreement_prefers_selected_verses_and_excludes_invalid_judgments():
    row = dict(answerable=True, status="accepted", context_gold="full",
               gold=dict(hit=1), verse_gold=dict(hit=0), verdict=PASS)
    summary = quality_summary([row, dict(row, verdict=None)])
    assert summary["invalid"] == summary["graded"] == 1
    assert summary["passed"] == summary["passed_without_hit"] == 1
