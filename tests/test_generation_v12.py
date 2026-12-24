from types import SimpleNamespace as NS

from scripts import benchmark_ablation as ablation
from scripts import benchmark_generators as generators
from scripts import check_generation_v12 as check
from app.rag import event_hybrid


def test_paired_regression(monkeypatch):
    base = NS(dense_retriever=NS(embeddings=NS(model=NS(tokenizer=None))),
              bm25_retriever=NS(chunks=[]))
    rag = NS(generator=NS(llm=NS(model=check.MODEL)), retriever=base)
    cached = [({"id": key, "question": "private"}, ["original"]) for key in check.CASES]
    monkeypatch.setattr(generators, "prepare_dev", lambda: (rag, cached, {}))
    monkeypatch.setattr(ablation, "build_mapping", lambda _: {True: NS(match=lambda _: None)})
    monkeypatch.setattr(event_hybrid, "EventHybrid", lambda *args: None)
    monkeypatch.setattr(ablation.s, "ContextBuilder", lambda *args: None)
    monkeypatch.setattr(ablation.Path, "search", lambda *_: ([], ["experiment"], "applied"))
    monkeypatch.setattr(ablation, "context", lambda hits, *_: (hits, 0, None))

    def generate(rag, item, docs, pending):
        row = {"id": item["id"]}
        if docs == ["experiment"]:
            pending.append((row, {"answer": "private"}))
        return row

    def local(path, body):
        assert body["model"] == check.MODEL and body["think"] is False
        return {"message": {"content": '{"complete":false,"supported":true,"relevant":true}'}}

    monkeypatch.setattr(generators, "evaluate_one", generate)
    monkeypatch.setattr(generators, "local_api", local)
    rows, pending = check.run()
    assert len(rows) == 12 and len(pending) == 6
    assert [r["route"] for r in rows] == ["baseline", "applied", "applied", "baseline"] * 3
    assert all(r["grades"] == ["110", "110"] for r, _ in pending)
    assert "private" not in str(rows)
