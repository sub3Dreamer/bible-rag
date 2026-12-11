import numpy as np
import pytest

from app.rag.exact_retriever import ExactDenseRetriever


class FakeEmbeddings:
    def embed_query(self, question):
        return [1.0, 0.0]


class FakeCollection:
    metadata = {}

    def __init__(self, space):
        self.configuration = {"hnsw": {"space": space}}

    def get(self, include):
        ids = ["b", "a", "c", "d"]
        return {
            "ids": ids,
            "embeddings": np.array([[1, 1], [1, -1], [2, 0], [1, 0]]),
            "documents": ids,
            "metadatas": [dict(chunk_id=i, translation_id="kjv" if i == "d" else "krv",
                               book_id="GEN", book_name="창세기", chapter=1,
                               start_verse=1, end_verse=5) for i in ids],
        }


@pytest.mark.parametrize("space,expected", [("l2", ["a", "b", "c"]), ("cosine", ["c", "a", "b"])])
def test_rank_and_tie(space, expected):
    r = ExactDenseRetriever(collection=FakeCollection(space), embeddings=FakeEmbeddings())
    results = r.search("질문", k=100)
    assert [x["chunk_id"] for x in results] == expected
    assert results == r.search("질문", k=100)
    assert set(results[0]) == {"chunk_id", "translation_id", "book_id", "book_name", "chapter", "start_verse", "end_verse", "text", "distance"}
    assert results[0]["distance"] == pytest.approx(1 if space == "l2" else 0)
    assert r.search("질문", k=1) == results[:1]
    assert r.search("질문", translation_id="kjv")[0]["chunk_id"] == "d"
    assert r.search("질문", translation_id="unknown") == []
    results[0]["text"] = "changed"
    assert r.search("질문")[0]["text"] != "changed"


def test_invalid_inputs():
    r = ExactDenseRetriever(collection=FakeCollection("l2"), embeddings=FakeEmbeddings())
    with pytest.raises(ValueError):
        r.search(" ")
    with pytest.raises(ValueError):
        r.search("질문", k=0)
    with pytest.raises(ValueError):
        ExactDenseRetriever(collection=FakeCollection("ip"), embeddings=FakeEmbeddings())
