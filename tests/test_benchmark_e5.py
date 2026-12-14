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
