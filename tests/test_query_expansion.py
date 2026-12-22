import json
from types import SimpleNamespace

import pytest

from scripts import benchmark_query_expansion as bench


def chunk(n):
    return dict(chunk_id=str(n), translation_id="krv", book_id="TST", chapter=1,
                start_verse=n, end_verse=n+4, text="sensitive")


REF = dict(book="TST", chapter=1, start=5, end=7)


@pytest.mark.parametrize("change", [dict(start=True), dict(end=4), dict(chapter=2),
                                     dict(end=11), dict(book="ZZZ"), dict(start=0)])
def test_invalid_reference(change):
    assert bench.resolve([chunk(1), chunk(6)], REF | change) == ([], None)


def test_reference_requires_every_verse():
    assert bench.resolve([chunk(1), chunk(11)], REF | dict(end=12)) == ([], None)


def test_expansion_is_question_only_and_never_logs_text(monkeypatch):
    def api(path, body):
        assert path == "/api/chat"
        assert body["messages"] == [dict(role="system", content=bench.PROMPT),
                                    dict(role="user", content="private question")]
        assert body["think"] is False
        return dict(message=dict(content=json.dumps(dict(rewrite="private rewrite", reference=REF))))

    monkeypatch.setattr(bench, "local_api", api)
    engine = SimpleNamespace(bm25_retriever=SimpleNamespace(chunks=[chunk(6), chunk(1)]),
                             search=lambda q, k: [chunk(11), chunk(1)])
    row = bench.measure(engine, dict(question="private question", id="x", answerable=True,
                                    relevant_verses=[chunk(6)]))
    assert row["paths"]["guided"]["ids"] == ["1", "6", "11"]
    assert row["paths"]["base"]["hit"] == 0
    assert row["paths"]["guided"]["full_coverage"] == 1
    assert "private" not in json.dumps(row)
    assert "sensitive" not in json.dumps(row)


def test_invalid_output_keeps_base(monkeypatch):
    monkeypatch.setattr(bench, "local_api", lambda *_: dict(message=dict(content="{")))
    engine = SimpleNamespace(bm25_retriever=SimpleNamespace(chunks=[]),
                             search=lambda q, k: [chunk(11)])
    row = bench.measure(engine, dict(question="question", id="x", answerable=False))
    assert not row["valid"]
    assert all(path["ids"] == ["11"] for path in row["paths"].values())


def test_structured_mode_allows_null_and_uses_only_book_codes(monkeypatch):
    def api(path, body):
        choices = body["format"]["properties"]["reference"]["anyOf"]
        assert choices[0]["properties"]["book"]["enum"] == ["ABC", "TST"]
        assert choices[1] == {"type": "null"}
        assert body["messages"][0]["content"].endswith("ABC, TST")
        return dict(message=dict(content=json.dumps(dict(rewrite="word", reference=None))))

    monkeypatch.setattr(bench, "local_api", api)
    assert bench.expand("query", ["ABC", "TST"]) == ("word", None, True)


def test_reference_only_never_rewrites(monkeypatch):
    def api(path, body):
        assert set(body["format"]["properties"]) == {"reference"}
        return dict(message=dict(content=json.dumps(dict(reference=REF))))

    monkeypatch.setattr(bench, "local_api", api)
    engine = SimpleNamespace(bm25_retriever=SimpleNamespace(chunks=[chunk(1), chunk(6)]),
                             search=lambda q, k: [chunk(11)])
    row = bench.measure(engine, dict(question="sample", id="x", answerable=False), ["TST"], True)
    assert set(row["paths"]) == {"base", "guided"}
    assert row["paths"]["guided"]["ids"] == ["1", "6", "11"]
