"""Dense vector retrieval using Qdrant.

Dense retrieval works by:
  1. Convert the query to a vector (same embedding model used for indexing)
  2. Find the nearest vectors in Qdrant using cosine similarity
  3. Return the top-k most similar chunks

Strengths: great at semantic similarity ("dog" finds "puppy")
Weaknesses: misses exact keyword matches ("error code XY-123")

That's why we pair it with BM25 in the hybrid retriever.
"""

from __future__ import annotations

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from rag_platform.ingestion.embedder import Embedder
from rag_platform.models import Chunk, RetrievedChunk


class DenseRetriever:
    """Retrieves chunks using Qdrant vector similarity search.

    Handles both indexing (storing chunks) and retrieval (searching).
    """

    def __init__(
        self,
        embedder: Embedder,
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "rag_documents",
    ) -> None:
        self.embedder = embedder
        self.collection_name = collection_name
        self._client = QdrantClient(url=qdrant_url)

    def ensure_collection(self) -> None:
        """Create the Qdrant collection if it doesn't exist.

        Uses cosine distance because our embeddings are normalized.
        """
        collections = self._client.get_collections().collections
        exists = any(c.name == self.collection_name for c in collections)

        if not exists:
            self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.embedder.dimension,
                    distance=Distance.COSINE,
                ),
            )

    def index_chunks(self, chunks: list[Chunk]) -> int:
        """Embed and store chunks in Qdrant.

        Args:
            chunks: List of chunks to index.

        Returns:
            Number of chunks indexed.
        """
        if not chunks:
            return 0

        self.ensure_collection()

        # Embed all chunks in one batch (efficient)
        texts = [c.content for c in chunks]
        vectors = self.embedder.embed(texts)

        # Build Qdrant points
        points = [
            PointStruct(
                id=idx,
                vector=vector,
                payload={
                    "chunk_id": chunk.id,
                    "document_id": chunk.document_id,
                    "content": chunk.content,
                    "index": chunk.index,
                    "metadata": chunk.metadata,
                },
            )
            for idx, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]

        self._client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def search(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        """Search for chunks similar to the query.

        Args:
            query: The search query string.
            top_k: Number of results to return.

        Returns:
            List of RetrievedChunk sorted by similarity (highest first).
        """
        query_vector = self.embedder.embed_single(query)

        results = self._client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
        )

        retrieved: list[RetrievedChunk] = []
        for point in results.points:
            payload = point.payload or {}
            chunk = Chunk(
                id=str(payload.get("chunk_id", "")),
                document_id=str(payload.get("document_id", "")),
                content=str(payload.get("content", "")),
                index=int(payload.get("index", 0)),
                metadata=payload.get("metadata", {}),
            )
            retrieved.append(RetrievedChunk(chunk=chunk, score=point.score or 0.0, source="dense"))

        return retrieved

    def delete_collection(self) -> None:
        """Delete the collection (for cleanup/testing)."""
        self._client.delete_collection(self.collection_name)
