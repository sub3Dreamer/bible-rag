def is_relevant(
    passage: dict,
    relevant_verses: list[dict],
) -> bool:
    """검색된 청크가 정답 구절 범위와 겹치는지 확인한다."""

    for relevant in relevant_verses:
        if passage["book_id"] != relevant["book_id"]:
            continue

        if passage["chapter"] != relevant["chapter"]:
            continue

        overlaps = (
            passage["start_verse"] <= relevant["end_verse"]
            and passage["end_verse"] >= relevant["start_verse"]
        )

        if overlaps:
            return True

    return False


def collect_verse_ids(
    passages: list[dict],
) -> set[tuple[str, int, int]]:
    """구절 범위를 개별 구절 식별자 집합으로 변환한다."""

    verse_ids = set()

    for passage in passages:
        for verse in range(
            passage["start_verse"],
            passage["end_verse"] + 1,
        ):
            verse_ids.add(
                (
                    passage["book_id"],
                    passage["chapter"],
                    verse,
                )
            )

    return verse_ids


def calculate_range_recall(
    passages: list[dict],
    relevant_verses: list[dict],
) -> float:
    """검색된 정답 범위의 비율을 계산한다."""

    if not relevant_verses:
        return 0.0

    matched = set()

    for passage in passages:
        for index, relevant in enumerate(
            relevant_verses
        ):
            if is_relevant(passage, [relevant]):
                matched.add(index)

    return len(matched) / len(relevant_verses)


def calculate_verse_recall(
    passages: list[dict],
    relevant_verses: list[dict],
) -> float:
    """전체 정답 구절 중 실제 검색된 구절의 비율을 계산한다."""

    expected_verse_ids = collect_verse_ids(
        relevant_verses
    )

    if not expected_verse_ids:
        return 0.0

    retrieved_verse_ids = collect_verse_ids(
        passages
    )

    matched_verse_ids = (
        expected_verse_ids & retrieved_verse_ids
    )

    return (
        len(matched_verse_ids)
        / len(expected_verse_ids)
    )


def normalize_relevant_groups(
    relevant_verses: list[dict] | None = None,
    relevant_groups: list[list[dict]] | None = None,
) -> list[list[dict]]:
    """기존 v2 및 신규 v3 정답 구조를 그룹 구조로 통일한다."""

    if (
        relevant_verses is not None
        and relevant_groups is not None
    ):
        raise ValueError(
            "relevant_verses와 relevant_groups를 "
            "동시에 전달할 수 없습니다."
        )

    if relevant_groups is not None:
        if any(not group for group in relevant_groups):
            raise ValueError(
                "빈 정답 그룹은 허용되지 않습니다."
            )

        return relevant_groups

    if relevant_verses is not None:
        return [relevant_verses] if relevant_verses else []

    raise ValueError(
        "relevant_verses 또는 relevant_groups가 필요합니다."
    )


def evaluate_question(
    passages: list[dict],
    relevant_verses: list[dict] | None = None,
    *,
    relevant_groups: list[list[dict]] | None = None,
) -> dict:
    """한 질문에 대한 그룹 기반 검색 품질을 평가한다."""

    groups = normalize_relevant_groups(
        relevant_verses=relevant_verses,
        relevant_groups=relevant_groups,
    )

    # 모든 정답 그룹의 구절 범위를 하나의 리스트로 통합
    all_relevant_verses = [
        relevant
        for group in groups
        for relevant in group
    ]

    relevant_flags = [
        is_relevant(passage, all_relevant_verses)
        for passage in passages
    ]

    # Hit@K: 어느 정답 그룹이든 일부 구절을 검색했는가?
    hit = int(any(relevant_flags))

    # Reciprocal Rank: 최초 정답의 역순위
    reciprocal_rank = 0.0

    for rank, relevant in enumerate(
        relevant_flags, start=1
    ):
        if relevant:
            reciprocal_rank = 1.0 / rank
            break

    # 각 정답 그룹의 Range Recall 계산
    group_range_recalls = [
        calculate_range_recall(
            passages=passages,
            relevant_verses=group,
        )
        for group in groups
    ]

    # 각 정답 그룹의 Verse Recall 계산
    group_verse_recalls = [
        calculate_verse_recall(
            passages=passages,
            relevant_verses=group,
        )
        for group in groups
    ]

    # Range Recall@K: 가장 높은 그룹별 Range Recall
    recall = max(
        group_range_recalls,
        default=0.0,
    )

    # Verse Recall@K: 가장 높은 그룹별 Verse Recall
    verse_recall = max(
        group_verse_recalls,
        default=0.0,
    )

    # Full Coverage@K: 하나 이상의 정답 그룹을 완전히 검색했는가?
    full_coverage = int(
        any(
            score == 1.0
            for score in group_verse_recalls
        )
    )

    return {
        "hit": hit,
        "reciprocal_rank": reciprocal_rank,
        "recall": recall,
        "verse_recall": verse_recall,
        "full_coverage": full_coverage,
    }
