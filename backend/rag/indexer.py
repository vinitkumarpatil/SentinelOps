"""Hybrid index builder combining local Qdrant dense vectors and BM25 lexical search."""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from qdrant_client import QdrantClient, models

from backend.rag.chunker import chunk_runbooks_dir
from backend.rag.config import get_rag_settings
from backend.rag.schemas import BM25IndexPayload, DocumentChunk, IndexSummary

logger = logging.getLogger(__name__)

BM25_INDEX_FILENAME = "bm25_index.json"
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.:/-]*")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text while preserving exact SRE error codes and splitting compounds."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        cleaned = raw.strip("._:/-")
        if not cleaned:
            continue
        tokens.append(cleaned)
        if any(sep in cleaned for sep in ("_", ":", "/", "-")):
            for part in re.split(r"[_:/-]+", cleaned):
                if part and part != cleaned:
                    tokens.append(part)
    return tokens


def chunk_point_id(chunk_id: str) -> str:
    """Derive a deterministic UUID string for Qdrant from a chunk ID."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"sentinelops:{chunk_id}"))


class EmbeddingProvider(Protocol):
    """Protocol implemented by dense text embedding backends."""

    @property
    def model_name(self) -> str:
        """Identifier of the embedding model."""
        ...

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Return normalized float embedding vectors for each input string."""
        ...


class SentenceTransformerEmbedder:
    """Local sentence-transformers dense embedding provider."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self._model_name = model_name
        self._model = SentenceTransformer(model_name)

    @property
    def model_name(self) -> str:
        """Configured sentence-transformers model identifier."""
        return self._model_name

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode input texts into L2-normalized dense vectors."""
        if not texts:
            return []
        vectors = self._model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [[float(val) for val in row] for row in vectors]


class HybridIndexer:
    """Builds and persists the local Qdrant dense index and JSON BM25 lexical index."""

    def __init__(
        self,
        *,
        qdrant_db_path: Path | str | None = None,
        collection_name: str | None = None,
        embedder: EmbeddingProvider | None = None,
        embedding_model: str | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        settings = get_rag_settings()
        self._qdrant_db_path = (
            Path(qdrant_db_path) if qdrant_db_path is not None else settings.qdrant_db_path
        )
        self._collection_name = collection_name or settings.qdrant_collection_name
        self._embedder: EmbeddingProvider = (
            embedder
            if embedder is not None
            else SentenceTransformerEmbedder(embedding_model or settings.embedding_model)
        )
        self._owns_client = client is None
        if client is not None:
            self._client = client
        else:
            self._qdrant_db_path.mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=str(self._qdrant_db_path))

    @property
    def bm25_index_path(self) -> Path:
        """Location of the persisted BM25 corpus JSON file."""
        return self._qdrant_db_path / BM25_INDEX_FILENAME

    def close(self) -> None:
        """Release the local Qdrant storage lock when owned by this instance."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> HybridIndexer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def index_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        *,
        runbooks_dir: Path | str,
        documents_indexed: int,
    ) -> IndexSummary:
        """Persist chunks to both Qdrant (dense cosine) and JSON BM25 index."""
        if not chunks:
            raise ValueError("Cannot build hybrid index from an empty chunk sequence")

        texts = [chunk.content for chunk in chunks]
        embeddings = self._embedder.encode(texts)
        if len(embeddings) != len(chunks) or not embeddings[0]:
            raise ValueError("Embedder returned mismatched or empty embedding vectors")

        embedding_dim = len(embeddings[0])

        if self._client.collection_exists(self._collection_name):
            self._client.delete_collection(self._collection_name)

        self._client.create_collection(
            collection_name=self._collection_name,
            vectors_config=models.VectorParams(
                size=embedding_dim,
                distance=models.Distance.COSINE,
            ),
        )

        points = [
            models.PointStruct(
                id=chunk_point_id(chunk.chunk_id),
                vector=vector,
                payload=chunk.model_dump(mode="json"),
            )
            for chunk, vector in zip(chunks, embeddings, strict=True)
        ]
        self._client.upsert(collection_name=self._collection_name, points=points)

        bm25_payload = BM25IndexPayload(
            chunks=list(chunks),
            tokenized_corpus=[tokenize_for_bm25(chunk.content) for chunk in chunks],
        )
        self._qdrant_db_path.mkdir(parents=True, exist_ok=True)
        self.bm25_index_path.write_text(
            bm25_payload.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )

        return IndexSummary(
            runbooks_dir=Path(runbooks_dir),
            qdrant_db_path=self._qdrant_db_path,
            collection_name=self._collection_name,
            documents_indexed=documents_indexed,
            chunks_indexed=len(chunks),
            embedding_model=self._embedder.model_name,
            embedding_dim=embedding_dim,
        )

    def index_runbooks(
        self,
        runbooks_dir: Path | str | None = None,
        *,
        max_chunk_chars: int | None = None,
    ) -> IndexSummary:
        """Chunk all Markdown runbooks in `runbooks_dir` and build the hybrid index."""
        settings = get_rag_settings()
        target_dir = Path(runbooks_dir) if runbooks_dir is not None else settings.runbooks_dir
        chunk_limit = max_chunk_chars if max_chunk_chars is not None else settings.max_chunk_chars

        doc_count, chunks = chunk_runbooks_dir(target_dir, max_chunk_chars=chunk_limit)
        return self.index_chunks(
            chunks,
            runbooks_dir=target_dir,
            documents_indexed=doc_count,
        )


def load_bm25_index(qdrant_db_path: Path | str) -> BM25IndexPayload:
    """Load and validate the persisted BM25 corpus JSON payload."""
    index_path = Path(qdrant_db_path) / BM25_INDEX_FILENAME
    if not index_path.is_file():
        raise FileNotFoundError(f"BM25 index file not found: {index_path}")
    return BM25IndexPayload.model_validate_json(index_path.read_text(encoding="utf-8"))


def main() -> None:
    """CLI entrypoint to index runbooks into local Qdrant + BM25 storage."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = get_rag_settings()
    with HybridIndexer(
        qdrant_db_path=settings.qdrant_db_path,
        collection_name=settings.qdrant_collection_name,
        embedding_model=settings.embedding_model,
    ) as indexer:
        summary = indexer.index_runbooks(
            runbooks_dir=settings.runbooks_dir,
            max_chunk_chars=settings.max_chunk_chars,
        )
    logger.info(
        "Indexed %d documents into %d chunks (dim=%d) at %s",
        summary.documents_indexed,
        summary.chunks_indexed,
        summary.embedding_dim,
        summary.qdrant_db_path,
    )


if __name__ == "__main__":
    main()
