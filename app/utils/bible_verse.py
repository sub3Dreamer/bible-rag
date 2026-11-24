import sqlite3
from pathlib import Path


# 프로젝트 루트 / data / bible.db
DB_PATH = Path(__file__).resolve().parents[2] / "data" / "bible.db"


def get_verses_by_chunk_id(chunk_id: str) -> str:
    """
    chunk_id에 해당하는 성경 구절을 SQLite에서 조회한다.

    예:
        krv:PSA:23:1-5

    반환:
        1절: 여호와는 나의 목자시니...
        2절: 그가 나를 푸른 초장에...
    """
    try:
        translation_id, book_id, chapter, verse_range = chunk_id.split(":")
        start_verse, end_verse = map(int, verse_range.split("-"))
        chapter = int(chapter)
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"잘못된 chunk_id 형식: {chunk_id}") from exc

    if chapter < 1 or start_verse < 1 or end_verse < start_verse:
        raise ValueError(f"잘못된 장절 범위: {chunk_id}")

    if not DB_PATH.is_file():
        raise FileNotFoundError(f"성경 DB 파일을 찾을 수 없습니다: {DB_PATH}")

    # SQLite 읽기 전용 연결
    db_uri = f"{DB_PATH.as_uri()}?mode=ro"

    with sqlite3.connect(db_uri, uri=True) as conn:
        rows = conn.execute(
            """
            SELECT verse, text
            FROM verses
            WHERE translation_id = ?
              AND book_id = ?
              AND chapter = ?
              AND verse BETWEEN ? AND ?
            ORDER BY verse ASC
            """,
            (
                translation_id,
                book_id,
                chapter,
                start_verse,
                end_verse,
            ),
        ).fetchall()

    if not rows:
        return "해당 구절을 찾을 수 없습니다."

    return "\n".join(
        f"{verse}절: {text}"
        for verse, text in rows
    )