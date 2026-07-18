import pytest

from rag_prototype.embedder import HashingEmbedder
from rag_prototype.embedding import cosine_similarity


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


def test_embed_is_deterministic(embedder: HashingEmbedder) -> None:
    text1 = "These are not the droids you're looking for"
    text2 = "These are not the droids you're looking for"

    assert embedder.embed(text1) == embedder.embed(text2)


@pytest.mark.parametrize(
    "text",
    [
        "Text to embed here",
        "Another text to embed \
with other words",
    ],
)
def test_embedding_has_length_of_dimensions(
    text: str, embedder: HashingEmbedder
) -> None:
    assert len(embedder.embed(text)) == embedder.dimensions


def test_shared_tokens_produce_positive_similarity(
    embedder: HashingEmbedder,
) -> None:
    text1 = "These are not the droids you're looking for"
    text2 = "hese are the droids you're looking for"

    embed1 = embedder.embed(text1)
    embed2 = embedder.embed(text2)

    assert cosine_similarity(embed1, embed2) > 0.8


def test_disjoint_vocabularies_produce_near_zero_similarity(
    embedder: HashingEmbedder,
) -> None:
    text1 = "I'm an interpreter. I'm not supposed to know a power socket from a computer terminal."
    text2 = "You said we'd be safe back here."

    embed1 = embedder.embed(text1)
    embed2 = embedder.embed(text2)

    assert cosine_similarity(embed1, embed2) < 0.1


def test_non_empty_text_never_yields_zero_vector(
    embedder: HashingEmbedder,
) -> None:
    text = "This test should have at least one non-zero component"
    embed = embedder.embed(text)

    assert any(component != 0.0 for component in embed)


@pytest.mark.parametrize("text", ["", "    ", "   .  :"])
def test_empty_or_tokenless_text_raises(text: str, embedder: HashingEmbedder) -> None:
    with pytest.raises(ValueError, match="cannot embed text with no tokens"):
        embedder.embed(text)
