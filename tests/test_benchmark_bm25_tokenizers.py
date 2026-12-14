from app.rag.bm25_retriever import BM25Retriever, tokenize
from scripts.benchmark_bm25_tokenizers import TOKENIZERS


def test_ngram_boundaries_and_short_words():
    text = "가나다라 마 ABC 12"
    assert TOKENIZERS["bigram"](text) == ["2:가나", "2:나다", "2:다라", "마", "abc", "12"]
    assert TOKENIZERS["trigram"](text) == ["3:가나다", "3:나다라", "마", "abc", "12"]
    assert TOKENIZERS["regex_bigram"](text) == [
        "가나다라", "2:가나", "2:나다", "2:다라", "마", "abc", "12",
    ]


def test_tokenizer_applies_to_corpus_and_query():
    chunks = [
        dict(chunk_id=str(i), translation_id="krv", book_id="X", book_name="X",
             chapter=1, start_verse=i, end_verse=i, text=word)
        for i, word in enumerate(("가나다라", "나목", "서쪽"), 1)
    ]
    baseline = BM25Retriever(chunks=chunks)
    assert baseline.tokenizer is tokenize
    assert baseline.search("가나다") == []
    candidate = BM25Retriever(chunks=chunks, tokenizer=TOKENIZERS["bigram"])
    assert [p["chunk_id"] for p in candidate.search("가나다")] == ["1"]
