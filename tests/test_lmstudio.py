import json

import httpx
import pytest

from rag_prototype.lmstudio import EmbeddingError, LMStudioEmbedder


def make_embedder(
    handler: httpx.MockTransport, model: str = "test-model"
) -> LMStudioEmbedder:
    """Build an embedder whose client is backed by a fake transport."""
    client = httpx.Client(transport=handler)

    return LMStudioEmbedder(model=model, client=client)


def ok_handler_for(embedding: list[float]) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"embedding": embedding}]})

    return httpx.MockTransport(handle)


def generic_handler_for(
    *, status: int, body: dict | None = None
) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=body)

    return httpx.MockTransport(handle)


def test_embed_returns_tuple_of_floats_from_response() -> None:
    handler = ok_handler_for([0.1, 0.2, 0.3])
    embedder = make_embedder(handler)
    result = embedder.embed("text chunk to embed")

    assert result == (0.1, 0.2, 0.3)


def test_embed_sends_correct_request() -> None:
    requests = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"data": [{"embedding": [0.0]}]})

    embedder = make_embedder(httpx.MockTransport(handle), "latest-one")
    embedder.embed("chunk to embed")

    assert requests[0].url.path.endswith("/embeddings")
    assert json.loads(requests[0].content) == {
        "model": "latest-one",
        "input": "chunk to embed",
    }


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_or_whitespace_text_is_rejected(text: str) -> None:
    embedder = LMStudioEmbedder(model="test-model", client=None)

    with pytest.raises(ValueError, match="text cannot be empty"):
        embedder.embed(text)


def test_http_error_status_propagates() -> None:
    handler = generic_handler_for(status=500)
    embedder = make_embedder(handler)

    with pytest.raises(httpx.HTTPStatusError):
        embedder.embed("This will fail")


@pytest.mark.parametrize(
    "bad_body",
    [
        {},  # no "data" key
        {"data": []},  # empty list
        {"data": [{}]},  # item missing "embedding"
    ],
)
def test_malformed_response_raises_embedding_error(bad_body: dict) -> None:
    handler = generic_handler_for(status=200, body=bad_body)
    embedder = make_embedder(handler)

    with pytest.raises(EmbeddingError, match="malformed embedding response"):
        embedder.embed("This will fail")
