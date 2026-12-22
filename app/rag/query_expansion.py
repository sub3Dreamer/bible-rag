"""Question-only Ollama retrieval hints shared by the local lab and benchmark."""
import json

from app.rag.model_config import DEFAULT_MODEL as MODEL

PROMPT = """한국어 개역한글 검색용 질문 분석기입니다. 질문에 답하지 말고 JSON 객체 하나만 출력하세요.
rewrite에는 원래 의도를 유지하며 본문에 등장할 법한 인물, 행동, 구체적 표현으로 바꾼 검색문 한 문장만 쓰세요.
확실하게 특정할 수 있는 대표 본문 한 곳이 있을 때만 reference에 book(영문 대문자 USFM 코드), chapter, start, end(양의 정수, 동일 장)를 넣으세요.
확신이 없거나 성경 밖의 질문이면 reference는 null입니다. 장절이나 사건을 지어내지 마세요."""
OPTIONS = dict(temperature=0, num_ctx=4096, num_predict=256, seed=42)
def output_schema(books):
    number = dict(type="integer", minimum=1, maximum=200)
    span = dict(type="object", required=["book", "chapter", "start", "end"],
                properties=dict(book=dict(type="string", enum=books), chapter=number,
                                start=number, end=number), additionalProperties=False)
    return dict(type="object", required=["rewrite", "reference"], additionalProperties=False,
                properties=dict(rewrite=dict(type="string"),
                                reference=dict(anyOf=[span, dict(type="null")])))


REF_PROMPT = """성경 질문에서 가리키는 본문의 위치를 추정하세요. 검색 후보로 가장 유력한 한 곳만 reference에 담으세요.
book은 USFM 책 코드, chapter는 장, start와 end는 같은 장 안의 시작 절과 끝 절입니다.
관련 성경 본문을 특정하기 어렵거나 성경 밖의 질문이면 reference는 null입니다."""


def expand(question, books=None, reference_only=False, *, local_api):
    prompt = REF_PROMPT if reference_only else PROMPT
    fmt = output_schema(books) if books else "json"
    if books:
        prompt += "\n허용되는 성경 책 코드: " + ", ".join(books)
    if reference_only:
        del fmt["properties"]["rewrite"]
        fmt["required"] = ["reference"]
    response = local_api("/api/chat", dict(model=MODEL, stream=False, think=False,
        format=fmt, options=OPTIONS, messages=[dict(role="system", content=prompt),
                                                 dict(role="user", content=question)]))
    try:
        value = json.loads(response["message"]["content"])
    except (KeyError, TypeError, ValueError):
        return "", None, False
    if not isinstance(value, dict):
        return "", None, False
    if reference_only:
        return "", value.get("reference"), "reference" in value
    rewrite = value.get("rewrite")
    valid = isinstance(rewrite, str) and 0 < len(rewrite.strip()) <= 300
    return rewrite.strip() if valid else "", value.get("reference"), valid


def resolve(chunks, ref):
    if not isinstance(ref, dict) or not isinstance(ref.get("book"), str):
        return [], None
    chapter, start, end = (ref.get(key) for key in ("chapter", "start", "end"))
    if not all(type(v) is int and 0 < v <= 200 for v in (chapter, start, end)) or end < start:
        return [], None
    matches = sorted((c for c in chunks if c["translation_id"] == "krv"
                      and c["book_id"] == ref["book"] and c["chapter"] == chapter
                      and c["start_verse"] <= end and c["end_verse"] >= start),
                     key=lambda c: c["start_verse"])
    covered = {i for c in matches for i in range(c["start_verse"], c["end_verse"] + 1)}
    if not set(range(start, end + 1)) <= covered:
        return [], None
    return matches, dict(book_id=ref["book"], chapter=chapter, start_verse=start, end_verse=end)


def prioritize(matches, ranked):
    seen = {c["chunk_id"] for c in matches}
    return (matches + [c for c in ranked if c["chunk_id"] not in seen])[:50]
