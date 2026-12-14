"""Experimental query decomposition and candidate-local concept tagging."""
import re

from app.rag.fusion import reciprocal_rank_fusion
from app.rag.hybrid_retriever import DEFAULT_CANDIDATE_K, DEFAULT_RRF_K

# Surface variants only. Each event requires all its cues within one passage.
CONCEPTS = {
    "forgiveness": r"용서|사하[시여]|사함|사죄",
    "faith": r"믿음|믿다|믿는|신앙",
    "deeds": r"행함|행위|실천",
    "love": r"사랑|애정",
    "mercy": r"자비|긍휼|불쌍히",
    "wisdom": r"지혜|슬기",
    "prayer": r"기도|간구",
    "repentance": r"회개|돌이키",
    "salvation": r"구원|구출|건지시",
    "law": r"계명|율법|법도",
    "peace": r"평화|평안|화평",
    "promise": r"약속|언약",
    "grace": r"은혜|은총",
    "creation": r"창조|지으시",
    "resurrection": r"부활|다시 살아",
}
EVENTS = {
    "exodus": (r"출애굽|애굽|이집트", r"출애굽|나오|인도하여 내"),
    "flood": (r"노아", r"홍수|방주"),
    "crucifixion": (r"십자가", r"죽|못 박"),
    "baptism": (r"세례|침례", r"받|베풀"),
    "battle": (r"싸움|전투|전쟁|싸우|대결", r"군대|군사|장수"),
}
JOIN = re.compile(r"\s*(?:그리고|또한|및|그러나)\s+|(?<=[가-힣])(?:와|과)\s+|[?？;]\s*")


def tags(text):
    result = {name for name, pattern in CONCEPTS.items() if re.search(pattern, text)}
    result.update(name for name, cues in EVENTS.items() if all(re.search(c, text) for c in cues))
    return result


def clauses(question):
    if re.search(r"""["'“”‘’「」]""", question):
        return []
    parts = [s.strip() for s in JOIN.split(question) if s.strip()]
    if 2 <= len(parts) <= 3 and all(len(s) >= 2 for s in parts):
        return parts
    return []


class ConceptRetriever:
    def __init__(self, hybrid, *, use_tags, decompose):
        self.hybrid = hybrid
        self.use_tags = use_tags
        self.decompose = decompose

    def search(self, question, translation_id="krv", k=5):
        if k <= 0:
            return []
        parts = clauses(question) if self.decompose else []
        query_tags = tags(question) if self.use_tags else set()
        if not parts and not query_tags:
            return self.hybrid.search(question, translation_id=translation_id, k=k)

        depth = max(k, DEFAULT_CANDIDATE_K)
        lists = [self.hybrid.search(q, translation_id=translation_id, k=depth)
                 for q in [question, *parts]]
        if query_tags:
            matches = {}
            for candidates in lists:
                for row in candidates:
                    matches.setdefault(row["chunk_id"], row)
            scores = {key: len(query_tags & tags(row["text"])) for key, row in matches.items()}
            matched = [row for key, row in matches.items() if scores[key]]
            if matched:
                lists.append(sorted(matched, key=lambda row: -scores[row["chunk_id"]]))
        if len(lists) == 1:
            return lists[0][:k]
        return reciprocal_rank_fusion(lists, k=k, rrf_k=DEFAULT_RRF_K)
