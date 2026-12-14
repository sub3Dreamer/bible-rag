from scripts.benchmark_rrf import grid


def passage(i):
    return dict(chunk_id=str(i), book_id="X", chapter=1, start_verse=i, end_verse=i)


class FakeRetriever:
    def __init__(self, ids):
        self.passages = [passage(i) for i in ids]
        self.calls = []

    def search(self, question, translation_id, k):
        self.calls.append(k)
        return self.passages[:k]


def test_grid_reuses_prefixes_and_distinguishes_two_types_of_miss():
    dense = FakeRetriever(range(1, 11))
    lexical = FakeRetriever(range(1, 10))
    item = dict(id="q001", question="synthetic", translation_id="krv",
                relevant_groups=[[passage(10)]])
    rows = grid(dense, lexical, [item], depths=(5, 10), rrf_values=(1, 10))
    assert dense.calls == lexical.calls == [10]
    assert len(rows) == 4
    for row in rows:
        assert row["quality"]["hit"] == 0
        if row["candidate_k"] == 5:
            assert row["candidate_miss_ids"] == ["q001"]
            assert row["ranked_miss_ids"] == []
        else:
            assert row["candidate_miss_ids"] == []
            assert row["ranked_miss_ids"] == ["q001"]


def test_quality_ties_prefer_shallower_candidates_then_smaller_rrf():
    item = dict(id="q001", question="synthetic", translation_id="krv",
                relevant_groups=[[passage(1)]])
    rows = grid(FakeRetriever([1]), FakeRetriever([1]), [item],
                depths=(10, 5), rrf_values=(10, 1))
    assert [(r["candidate_k"], r["rrf_k"]) for r in rows] == [(5, 1), (5, 10), (10, 1), (10, 10)]
