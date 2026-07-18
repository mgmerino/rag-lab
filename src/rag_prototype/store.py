from dataclasses import dataclass
from typing import Protocol

from rag_prototype.embedding import EmbeddedChunk, Embedding, cosine_similarity


@dataclass(frozen=True)
class RetrievedChunk:
    embed_chunk: EmbeddedChunk
    score: float


class VectorStore(Protocol):
    def add(self, chunk: EmbeddedChunk) -> None: ...
    def search(self, query: Embedding, k: int) -> list[RetrievedChunk]: ...


class InMemoryVectorStore:
    def __init__(self) -> None:
        self.chunks: list[EmbeddedChunk] = []

    def add(self, chunk: EmbeddedChunk) -> None:
        self.chunks.append(chunk)

    def search(self, query: Embedding, k: int) -> list[RetrievedChunk]:
        if k <= 0:
            raise ValueError("number of results must be positive")

        if not self.chunks:
            return []

        retrieved_chunks: list[RetrievedChunk] = []
        for embed_chunk in self.chunks:
            score = cosine_similarity(query, embed_chunk.embedding)
            retrieved_chunks.append(RetrievedChunk(embed_chunk, score))

        # Sort results by decreasing score
        ranked = sorted(retrieved_chunks, key=lambda rc: rc.score, reverse=True)

        return ranked[:k]
