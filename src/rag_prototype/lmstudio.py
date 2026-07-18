import httpx

from rag_prototype.embedding import Embedding


class EmbeddingError(Exception):
    """Raised when an embedding request fails or returns a malformed response."""


class LMStudioEmbedder:
    base_url: str = "http://localhost:1234/v1"

    def __init__(self, *, model: str, client: httpx.Client | None = None) -> None:
        self.client = client or httpx.Client()
        self.model = model

    def embed(self, text: str) -> Embedding:
        if not text.strip():
            raise ValueError("text cannot be empty")

        payload = {"model": self.model, "input": text}
        res = self.client.post(f"{self.base_url}/embeddings", json=payload)
        res.raise_for_status()

        body = res.json()
        try:
            embedding = body["data"][0]["embedding"]
        except (KeyError, IndexError, TypeError) as exc:
            raise EmbeddingError(f"malformed embedding response: {body!r}") from exc

        return tuple(embedding)
