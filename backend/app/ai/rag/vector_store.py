"""
FAISS-based vector store for RAG.
Embeddings are generated using sentence-transformers (local, no API cost).
Chunks and metadata are persisted to disk alongside the FAISS index.
"""
import json
import pickle
import asyncio
from pathlib import Path
from typing import Optional
import numpy as np
from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

STORE_PATH = Path(settings.vector_store_path)


class FAISSVectorStore:
    """
    Thread-safe FAISS vector store with persistent metadata.
    Metadata maps chunk index → {document_id, filename, chunk_text, chunk_index}.
    """

    def __init__(self):
        self._index = None
        self._metadata: list[dict] = []
        self._embedder = None
        self._lock = asyncio.Lock()
        self._initialized = False

    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading embedding model", model=settings.embedding_model)
            self._embedder = SentenceTransformer(settings.embedding_model)
        return self._embedder

    def _load(self) -> None:
        """Load index and metadata from disk if they exist."""
        import faiss
        STORE_PATH.mkdir(parents=True, exist_ok=True)
        index_path = STORE_PATH / "index.faiss"
        meta_path = STORE_PATH / "metadata.json"

        if index_path.exists() and meta_path.exists():
            self._index = faiss.read_index(str(index_path))
            with open(meta_path, "r") as f:
                self._metadata = json.load(f)
            logger.info("Vector store loaded", chunks=len(self._metadata))
        else:
            embedder = self._get_embedder()
            dim = embedder.get_sentence_embedding_dimension()
            self._index = faiss.IndexFlatIP(dim)  # Inner product (cosine after normalize)
            self._metadata = []
            logger.info("New vector store created", dim=dim)
        self._initialized = True

    def _save(self) -> None:
        import faiss
        STORE_PATH.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(STORE_PATH / "index.faiss"))
        with open(STORE_PATH / "metadata.json", "w") as f:
            json.dump(self._metadata, f)

    async def add_chunks(self, document_id: str, filename: str, chunks: list[str]) -> None:
        async with self._lock:
            if not self._initialized:
                self._load()

            embedder = self._get_embedder()
            embeddings = embedder.encode(chunks, normalize_embeddings=True, show_progress_bar=False)
            embeddings = np.array(embeddings, dtype="float32")

            # Remove existing chunks for this document (re-ingestion)
            self._metadata = [m for m in self._metadata if m.get("document_id") != document_id]

            start_idx = self._index.ntotal if hasattr(self._index, "ntotal") else 0
            self._index.add(embeddings)

            for i, chunk_text in enumerate(chunks):
                self._metadata.append({
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_text": chunk_text,
                    "chunk_index": i,
                })

            self._save()
            logger.info("Chunks added to vector store", document_id=document_id, count=len(chunks))

    async def search(
        self,
        query: str,
        document_ids: Optional[list[str]] = None,
        top_k: int = 5,
    ) -> list[dict]:
        async with self._lock:
            if not self._initialized:
                self._load()

            if self._index is None or self._index.ntotal == 0:
                return []

            embedder = self._get_embedder()
            query_vec = embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)
            query_vec = np.array(query_vec, dtype="float32")

            search_k = min(top_k * 3, self._index.ntotal)  # over-fetch then filter
            scores, indices = self._index.search(query_vec, search_k)

            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self._metadata):
                    continue
                meta = self._metadata[idx]
                # Filter by document_ids if specified
                if document_ids and meta["document_id"] not in document_ids:
                    continue
                results.append({
                    "document_id": meta["document_id"],
                    "source": meta["filename"],
                    "text": meta["chunk_text"],
                    "relevance_score": float(score),
                    "chunk_index": meta["chunk_index"],
                })
                if len(results) >= top_k:
                    break

            # Only return chunks with meaningful relevance
            results = [r for r in results if r["relevance_score"] > 0.1]
            return results

    async def delete_document(self, document_id: str) -> int:
        """Remove all chunks for a document. Returns number of chunks removed."""
        async with self._lock:
            if not self._initialized:
                self._load()

            # FAISS IndexFlatIP doesn't support deletion directly.
            # Rebuild the index without the document's chunks.
            import faiss

            remaining_meta = [m for m in self._metadata if m["document_id"] != document_id]
            removed_count = len(self._metadata) - len(remaining_meta)

            if removed_count == 0:
                return 0

            # Re-embed remaining chunks
            if remaining_meta:
                embedder = self._get_embedder()
                texts = [m["chunk_text"] for m in remaining_meta]
                embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
                embeddings = np.array(embeddings, dtype="float32")
                dim = embeddings.shape[1]
                new_index = faiss.IndexFlatIP(dim)
                new_index.add(embeddings)
            else:
                embedder = self._get_embedder()
                dim = embedder.get_sentence_embedding_dimension()
                new_index = faiss.IndexFlatIP(dim)

            self._index = new_index
            self._metadata = remaining_meta
            self._save()
            return removed_count

    async def get_document_chunk_count(self, document_id: str) -> int:
        async with self._lock:
            if not self._initialized:
                self._load()
            return sum(1 for m in self._metadata if m["document_id"] == document_id)


_vector_store: Optional[FAISSVectorStore] = None


def get_vector_store() -> FAISSVectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = FAISSVectorStore()
    return _vector_store


class RetrievalService:
    """High-level retrieval service used by the pipeline."""

    async def search(
        self,
        query: str,
        document_ids: Optional[list[str]] = None,
        top_k: int = 5,
    ) -> list[dict]:
        store = get_vector_store()
        return await store.search(query, document_ids=document_ids, top_k=top_k)


_retrieval_service: Optional[RetrievalService] = None


def get_retrieval_service() -> RetrievalService:
    global _retrieval_service
    if _retrieval_service is None:
        _retrieval_service = RetrievalService()
    return _retrieval_service
