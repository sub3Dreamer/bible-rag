"""One extractive recovery attempt for rejected, structurally valid citations."""
from app.rag.sufficiency import assess
from app.rag.verse_selection import select_verses


def eligible(generation, chunks):
    """Only called after the original verifier rejected the answer."""
    ids = set(generation["source_ids"])
    evidence = generation["evidence"]
    return (bool(ids) and ids == {item["source_id"] for item in evidence}
            and all(type(i) is int and 1 <= i <= len(chunks) for i in ids)
            and all(type(item["source_id"]) is int and item["quote"].strip() for item in evidence))


def recover(service, question, chunks, generation):
    indices = list(dict.fromkeys(generation["source_ids"]))
    candidates = [chunks[i - 1] for i in indices]
    mapping = {c["chunk_id"]: i for c, i in zip(candidates, indices)}
    if len(mapping) != len(indices):
        return "ambiguous", [], None
    llm = service.generator.llm
    try:
        selected = select_verses(llm, question, candidates)
    except ValueError:
        return "invalid", [], None
    if not selected:
        return "empty", [], None
    excerpts = [dict(chunk_id=v["chunk_id"], text=v["quote"]) for v in selected]
    decision = assess(llm, question, excerpts)
    if decision != "sufficient":
        return decision, [], None
    evidence = [dict(source_id=mapping[v["chunk_id"]], quote=v["quote"]) for v in selected]
    replacement = dict(answer="\n".join(v["quote"] for v in selected),
                       source_ids=list(dict.fromkeys(e["source_id"] for e in evidence)),
                       evidence=evidence)
    response = service.verified_response(question, chunks, replacement)
    if not response["sources"]:
        return "rejected", [], None
    return "recovered", selected, response
