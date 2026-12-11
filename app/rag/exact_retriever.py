from pathlib import Path

import chromadb
import numpy as np

from app.rag.local_embeddings import LocalE5Embeddings


ROOT_DIR = Path(__file__).resolve().parents[2]


class ExactDenseRetriever:
    """ChromaDB에 저장된 벡터를 메모리에 적재하여 전수 검색한다."""

    def __init__(self, collection=None, embeddings=None,
                 collection_name: str = "bible_krv_e5_small_ef500"):
        self._client = None
        if collection is None:
            self._client = chromadb.PersistentClient(
                path=str(ROOT_DIR / "data" / "chroma_local")
            )
            collection = self._client.get_collection(name=collection_name)
        self.collection = collection
        self.embeddings = embeddings if embeddings is not None else LocalE5Embeddings()
        config = collection.configuration
        self.space = (config.get("hnsw") or {}).get("space") or (
            collection.metadata or {}
        ).get("hnsw:space")
        if self.space not in ("l2", "cosine"):
            raise ValueError(f"Unsupported distance metric: {self.space!r}")

        data = collection.get(include=["embeddings", "metadatas", "documents"])
        ids = data["ids"]
        if not ids or data["embeddings"] is None:
            raise ValueError("저장된 벡터가 없습니다.")
        vectors = np.asarray(data["embeddings"], dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(ids) or not np.isfinite(vectors).all():
            raise ValueError("저장 벡터가 올바르지 않습니다.")
        if len(set(ids)) != len(ids):
            raise ValueError("중복 벡터 ID가 있습니다.")
        if any(data[key] is None or len(data[key]) != len(ids) for key in ("metadatas", "documents")):
            raise ValueError("문서 또는 메타데이터가 누락되었습니다.")
        order = sorted(range(len(ids)), key=lambda i: ids[i])
        self._matrix = vectors[order].astype(np.float64)
        self.dimension = self._matrix.shape[1]
        self.count = len(ids)
        if self.space == "cosine":
            norms = np.linalg.norm(self._matrix, axis=1)
            if np.any(norms == 0):
                raise ValueError("Zero stored vector")
            self._matrix /= norms[:, None]
        self._rows = []
        groups = {}
        for index, i in enumerate(order):
            metadata = data["metadatas"][i]
            document = data["documents"][i]
            if not isinstance(metadata, dict) or metadata.get("chunk_id") != ids[i] or not isinstance(document, str):
                raise ValueError(f"Invalid stored document: {ids[i]}")
            row = {key: metadata[key] for key in (
                "chunk_id", "translation_id", "book_id", "book_name",
                "chapter", "start_verse", "end_verse"
            )}
            row["text"] = document
            self._rows.append(row)
            groups.setdefault(row["translation_id"], []).append(index)
        self._groups = {key: np.asarray(value, dtype=np.intp) for key, value in groups.items()}
        self._matrix.setflags(write=False)

    def search(self, question: str, translation_id: str = "krv", k: int = 5) -> list[dict]:
        if not question.strip():
            raise ValueError("질문은 비어 있을 수 없습니다.")
        if k < 1:
            raise ValueError("k는 1 이상이어야 합니다.")
        indices = self._groups.get(translation_id)
        if indices is None:
            return []
        query = np.asarray(self.embeddings.embed_query(question), dtype=np.float32).astype(np.float64)
        if query.shape != (self.dimension,) or not np.isfinite(query).all():
            raise ValueError("Invalid query vector")
        # 진단 스크립트와 동일한 거리 계산 방식으로 비교한다.
        matrix = self._matrix if len(indices) == self.count else self._matrix[indices]
        if self.space == "cosine":
            norm = np.linalg.norm(query)
            if norm == 0:
                raise ValueError("Zero query vector")
            distances = 1 - matrix @ (query / norm)
        else:
            distances = np.sum((matrix - query) ** 2, axis=1)
        # 초기 ID 정렬 + stable sort로 동점 순서를 고정한다.
        ranked = np.argsort(distances, kind="stable")[:k]
        return [dict(self._rows[indices[i]], distance=float(distances[i])) for i in ranked]
