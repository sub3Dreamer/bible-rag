from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.rag.hybrid_retriever import DEFAULT_TOP_K


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1000)
    translation_id: Literal["krv"] = "krv"
    k: int = Field(default=DEFAULT_TOP_K, ge=1, le=20)


class Passage(BaseModel):
    chunk_id: str
    book_id: str
    book_name: str
    chapter: int
    start_verse: int
    end_verse: int
    text: str


class SearchResult(BaseModel):
    results: list[Passage]


class Answer(BaseModel):
    status: Literal["answered", "abstained", "no_results"]
    answer: str
    sources: list[Passage]


class Error(BaseModel):
    code: str
