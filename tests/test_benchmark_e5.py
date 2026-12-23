from types import SimpleNamespace

import numpy as np
import pytest

from scripts.benchmark_e5 import ArrayCollection, build_matrix, corpus_digest


def docs():
    return [SimpleNamespace(id=str(i), page_content=str(i), metadata={"chunk_id": str(i)})
            for i in range(3)]


def test_batch_and_alignment():
    calls = []

    def embed(texts):
        calls.append(texts)
        return [np.eye(3)[int(i)] for i in texts]

    documents = docs()
    vectors = build_matrix(documents, SimpleNamespace(embed_documents=embed), 3, 2)
    assert calls == [["0", "1"], ["2"]]
    assert vectors.dtype == np.float32
    np.testing.assert_array_equal(vectors, np.eye(3))
    collection = ArrayCollection(documents, vectors)
    rows = collection.get(include=["embeddings", "documents", "metadatas"])
    assert rows["ids"] == rows["documents"] == [m["chunk_id"] for m in rows["metadatas"]]


@pytest.mark.parametrize("bad", [[0, 0], [float("nan"), 0], [1], [1, 1]])
def test_bad_matrix(bad):
    encoder = SimpleNamespace(embed_documents=lambda batch: [bad] * len(batch))
    with pytest.raises(ValueError):
        build_matrix(docs(), encoder, 2)


def test_digest_guards_content_and_order():
    changed = docs()
    assert corpus_digest(changed) == corpus_digest(docs())
    assert corpus_digest(changed[::-1]) != corpus_digest(docs())
    changed[0].page_content = "different"
    assert corpus_digest(changed) != corpus_digest(docs())


@pytest.mark.parametrize("prefix", ["", "Instruct: Retrieve passages.\nQuery: "])
def test_dense_encoder_only_instructs_queries(prefix):
    from scripts.benchmark_e5 import DenseEncoder
    batches = []

    def encode(texts, **kwargs):
        assert kwargs == dict(normalize_embeddings=True, show_progress_bar=False, prompt="")
        batches.append(texts)
        return np.ones((len(texts), 1))

    encoder = DenseEncoder(SimpleNamespace(encode=encode), prefix)
    assert encoder.embed_documents(["doc"]).shape == (1, 1)
    assert encoder.embed_query("question").shape == (1,)
    assert batches == [["doc"], [prefix + "question"]]


def test_probe_separates_candidate_hit_from_top_five():
    from scripts.benchmark_e5 import probe

    def search(question, k, translation_id="krv"):
        assert k == 50
        return [dict(chunk_id=str(i), book_id="LUK" if i == 6 else "TST",
                     chapter=10, start_verse=25, end_verse=37) for i in range(7)]

    engine = SimpleNamespace(search=search)
    for data in probe(engine, engine).values():
        assert data["ranks"] == [7]
        assert data["top5"]["hit"] == 0


def test_checkpoint_resumes_only_completed_batches(tmp_path):
    calls = []

    def encode(texts):
        calls.append(texts)
        if len(calls) == 2:
            raise InterruptedError
        return [np.eye(3)[int(i)] for i in texts]

    encoder = SimpleNamespace(embed_documents=encode)
    with pytest.raises(InterruptedError):
        build_matrix(docs(), encoder, 3, 2, checkpoint=tmp_path)
    actual = build_matrix(docs(), encoder, 3, 2, checkpoint=tmp_path)
    np.testing.assert_array_equal(actual, np.eye(3))
    assert calls == [["0", "1"], ["2"], ["2"]]
    np.save(tmp_path / "0.npy", np.zeros((2, 3)))
    with pytest.raises(ValueError):
        build_matrix(docs(), encoder, 3, 2, checkpoint=tmp_path)
