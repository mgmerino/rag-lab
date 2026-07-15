import pytest
from rag_prototype.domain import TextChunk
from rag_prototype.embedding import EmbeddedChunk, Embedding, cosine_similarity

def make_chunk(content: str = "hello") -> TextChunk:
    return TextChunk(
        source="test.txt",
        position=0,
        content=content,
        start_offset=0,
        end_offset=len(content),
    )

@pytest.fixture
def chunk() -> TextChunk:
    return make_chunk()

def test_cosine_similarity_deterministic_result() -> None:
    v1 = (1.0, 0.0, 0.0)
    v2 = (0.0, 1.0, 0.0)
    val1 = cosine_similarity(v1, v2)
    val2 = cosine_similarity(v1, v2)

    assert val1 == val2

def test_cosine_similarity_orthogonal_vectors_returns_zero() -> None:
    v1 = (1.0, 0.0, 0.0)
    v2 = (0.0, 1.0, 0.0)

    assert cosine_similarity(v1, v2) == pytest.approx(0.0)

def test_cosine_similarity_opposite_vectors_returns_minus_one() -> None:
    v1 = (1.0, 0.0, 0.0)
    v2 = (-1.0, 0.0, 0.0)

    assert cosine_similarity(v1, v2) == pytest.approx(-1.0)

def test_cosine_similarity_parallel_vectors_returns_one() -> None:
    v1 = (2.0, 0.0, 0.0)
    v2 = (1.0, 0.0, 0.0)

    assert cosine_similarity(v1, v2) == pytest.approx(1.0)

def test_cosine_similarity_identical_vectors_returns_one() -> None:
    v1 = (2.0, 0.0, 0.0)
    v2 = (2.0, 0.0, 0.0)

    assert cosine_similarity(v1, v2) == pytest.approx(1.0)

def test_cosine_similarity_vector_zero_raises_error() -> None:
    v1 = (0.0, 0.0, 0.0)
    v2 = (1.0, 0.0, 0.0)

    with pytest.raises(
        ValueError,
        match="embedding cannot be zero"
    ):
        cosine_similarity(v1, v2)

def test_cosine_similarity_mismatched_dimensions_raises_error() -> None:
    v1 = (2.0, 0.0, 0.0)
    v2 = (1.0, 0.0)

    with pytest.raises(
        ValueError,
        match="cannot compare vectors from different spaces"
    ):
        cosine_similarity(v1, v2)

@pytest.mark.parametrize("embedding", [(0.0, 0.0), (0.0, 0.0, 0.0)])
def test_zero_vector_raises_error(chunk: TextChunk, embedding: Embedding) -> None:
    with pytest.raises(
        ValueError,
        match="embedding cannot be zero"
    ):
        EmbeddedChunk(
            chunk = chunk,
            embedding = embedding,
            embedding_model = "test")

def test_empty_vector_raises_value_error(chunk: TextChunk) -> None:
    embedding = ()

    with pytest.raises(
        ValueError,
        match="embedding cannot be empty"
    ):
        EmbeddedChunk(
            chunk = chunk,
            embedding = embedding,
            embedding_model = "test")
