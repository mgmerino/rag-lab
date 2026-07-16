import re
import hashlib
from dataclasses import dataclass
from rag_prototype.embedding import Embedding
from typing import Protocol

class Embedder(Protocol):
    def embed(self, text: str) -> Embedding: ...

@dataclass
class HashingEmbedder:
    dimensions: int = 256

    def embed(self, text: str) -> Embedding:
        tokens = re.sub(r"[,:—.]", "", text.lower()).split()
        if not tokens:
            raise ValueError("cannot embed text with no tokens")

        vector = [0.0] * self.dimensions

        for token in tokens:
            hashed_token = hashlib.sha256(token.encode())
            component = int.from_bytes(hashed_token.digest()) % self.dimensions
            vector[component] += 1.0

        return tuple(vector)
