import pytest

from scripts.analyze_retrieval_failures import classify, group_samples, min_chunks, analyze


def span(a, b, chapter=1):
    return dict(book_id="X", chapter=chapter, start_verse=a, end_verse=b)


def test_block_alignment_and_chapters():
    assert min_chunks([[span(5, 6), span(6, 8), span(1, 5, 2)]]) == 3


def test_choose_complete_alternative():
    assert min_chunks([[span(1, 40)], [span(4, 6)]]) == 2


@pytest.mark.parametrize("hit,full,union,status,expected", [
    (1, 1, 1, "fusion_gain", "full"),
    (1, 0, 1, "maintained", "partial_top5"),
    (1, 0, 0, "fusion_gain", "partial_candidates"),
    (0, 0, 1, "fusion_loss", "fusion_loss"),
    (0, 0, 0, "candidate_miss", "candidate_miss"),
    (0, 0, 0, "candidate_hit_top5_miss", "candidate_hit_top5_miss"),
])
def test_outcome(hit, full, union, status, expected):
    row = dict(hybrid_top5=dict(hit=hit, full_coverage=full),
               fused_union=dict(full_coverage=union), status=status)
    assert classify(row, 2) == expected


def test_repeated_observations():
    sample = dict(id="q001", category="semantic", hit=1, reciprocal_rank=1,
                  recall=1, verse_recall=1, full_coverage=1)
    categories = {"q001": "semantic"}
    assert len(group_samples([sample]*3, 3, categories)) == 1
    with pytest.raises(ValueError):
        group_samples([sample], 3, categories)
    with pytest.raises(ValueError):
        group_samples([sample, dict(sample, hit=0)], 2, categories)


def test_reject_test_split():
    with pytest.raises(ValueError):
        analyze({"metadata": {"split": "test"}}, {}, {})
