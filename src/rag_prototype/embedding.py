import math
from dataclasses import dataclass

from rag_prototype.domain import TextChunk

Embedding = tuple[float, ...]


@dataclass(frozen=True)
class EmbeddedChunk:
    chunk: TextChunk
    embedding: Embedding
    embedding_model: str

    def __post_init__(self) -> None:
        if len(self.embedding) == 0:
            raise ValueError("embedding cannot be empty")

        if all(component == 0.0 for component in self.embedding):
            raise ValueError("embedding cannot be zero")


def cosine_similarity(a: Embedding, b: Embedding) -> float:
    if len(a) != len(b):
        raise ValueError("cannot compare vectors from different spaces")
    if all(component == 0.0 for component in a) or all(
        component == 0.0 for component in b
    ):
        raise ValueError("embedding cannot be zero")

    return _dot_product(a, b) / (_magnitude(a) * _magnitude(b))


def _dot_product(a: Embedding, b: Embedding) -> float:
    return sum(a_i * b_i for a_i, b_i in zip(a, b))


def _magnitude(v: Embedding) -> float:
    return math.hypot(*v)
