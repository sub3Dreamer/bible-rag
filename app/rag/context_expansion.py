"""Assemble whole source chunks under an explicit context budget."""
from collections import defaultdict


def format_context(chunks):
    return "\n\n".join(
        f"[자료 {index}]\n출처: {chunk['chunk_id']}\n내용: {chunk['text']}"
        for index, chunk in enumerate(chunks, 1)
    )


class ContextBuilder:
    def __init__(self, chunks, count_tokens):
        self.count_tokens = count_tokens
        chapters = defaultdict(list)
        self.positions = {}
        for chunk in chunks:
            key = (chunk["translation_id"], chunk["book_id"], chunk["chapter"])
            chapters[key].append(chunk)
        for chapter in chapters.values():
            chapter.sort(key=lambda c: c["start_verse"])
            previous = 0
            for index, chunk in enumerate(chapter):
                cid = chunk["chunk_id"]
                if cid in self.positions or chunk["start_verse"] <= previous:
                    raise ValueError("Duplicate or overlapping source chunks")
                self.positions[cid] = (chapter, index)
                previous = chunk["end_verse"]

    def candidates(self, hits, mode):
        # Preserve retrieval priority, then add context in anchor order.
        anchors = [self.positions[h["chunk_id"]] for h in hits]
        for chapter, index in anchors:
            yield chapter[index]
        for chapter, index in anchors:
            if mode == "parent":
                # Pair children (0,1), (2,3), ... within the chapter.
                indices = (index ^ 1,)
            elif mode == "adjacent":
                indices = (index - 1, index + 1)
            else:
                return
            for neighbor in indices:
                if 0 <= neighbor < len(chapter):
                    yield chapter[neighbor]

    def build(self, hits, mode, budget):
        if mode not in ("top5", "parent", "adjacent") or budget <= 0:
            raise ValueError("Invalid context strategy or budget")
        selected, seen = [], set()
        tokens = 0
        for chunk in self.candidates(hits, mode):
            cid = chunk["chunk_id"]
            if cid in seen:
                continue
            seen.add(cid)
            size = self.count_tokens(format_context([*selected, chunk]))
            if size <= budget:
                selected.append(chunk)
                tokens = size
        return selected, tokens
