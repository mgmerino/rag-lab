import pytest

from rag_prototype.chunking import chunk_document
from rag_prototype.domain import Document, TextChunk


def make_document(
    content: str,
    *,
    source: str = "test.txt",
) -> Document:
    return Document(
        source=source,
        content=content,
        metadata={},
    )


def test_empty_document_produces_no_chunks() -> None:
    document = make_document("")

    chunks = chunk_document(
        document,
        chunk_size=4,
        overlap=1,
    )

    assert chunks == []


def test_document_shorter_than_chunk_size_produces_one_chunk() -> None:
    document = make_document("ABC")

    chunks = chunk_document(
        document,
        chunk_size=10,
        overlap=2,
    )

    assert chunks == [
        TextChunk(
            source="test.txt",
            position=0,
            content="ABC",
            start_offset=0,
            end_offset=3,
        )
    ]


def test_document_equal_to_chunk_size_produces_one_chunk() -> None:
    document = make_document("ABCD")

    chunks = chunk_document(
        document,
        chunk_size=4,
        overlap=1,
    )

    assert chunks == [
        TextChunk(
            source="test.txt",
            position=0,
            content="ABCD",
            start_offset=0,
            end_offset=4,
        )
    ]


def test_document_is_split_into_overlapping_chunks() -> None:
    document = make_document("ABCDEFGHIJ")

    chunks = chunk_document(
        document,
        chunk_size=4,
        overlap=1,
    )

    assert chunks == [
        TextChunk(
            source="test.txt",
            position=0,
            content="ABCD",
            start_offset=0,
            end_offset=4,
        ),
        TextChunk(
            source="test.txt",
            position=1,
            content="DEFG",
            start_offset=3,
            end_offset=7,
        ),
        TextChunk(
            source="test.txt",
            position=2,
            content="GHIJ",
            start_offset=6,
            end_offset=10,
        ),
    ]


def test_zero_overlap_produces_adjacent_chunks() -> None:
    document = make_document("ABCDEFGHIJ")

    chunks = chunk_document(
        document,
        chunk_size=4,
        overlap=0,
    )

    assert chunks == [
        TextChunk(
            source="test.txt",
            position=0,
            content="ABCD",
            start_offset=0,
            end_offset=4,
        ),
        TextChunk(
            source="test.txt",
            position=1,
            content="EFGH",
            start_offset=4,
            end_offset=8,
        ),
        TextChunk(
            source="test.txt",
            position=2,
            content="IJ",
            start_offset=8,
            end_offset=10,
        ),
    ]


def test_final_chunk_may_be_shorter_than_chunk_size() -> None:
    document = make_document("ABCDEFG")

    chunks = chunk_document(
        document,
        chunk_size=4,
        overlap=0,
    )

    assert chunks[-1].content == "EFG"
    assert chunks[-1].start_offset == 4
    assert chunks[-1].end_offset == 7


def test_source_is_propagated_to_every_chunk() -> None:
    document = make_document(
        "ABCDEFGHIJ",
        source="/etc/nixos/configuration.nix",
    )

    chunks = chunk_document(
        document,
        chunk_size=4,
        overlap=1,
    )

    assert all(
        chunk.source == "/etc/nixos/configuration.nix"
        for chunk in chunks
    )


def test_positions_are_zero_based_and_sequential() -> None:
    document = make_document("ABCDEFGHIJ")

    chunks = chunk_document(
        document,
        chunk_size=4,
        overlap=1,
    )

    assert [chunk.position for chunk in chunks] == [0, 1, 2]


def test_chunk_content_matches_its_document_offsets() -> None:
    document = make_document("ABCDEFGHIJ")

    chunks = chunk_document(
        document,
        chunk_size=4,
        overlap=1,
    )

    for chunk in chunks:
        assert (
            chunk.content
            == document.content[
                chunk.start_offset:chunk.end_offset
            ]
        )


def test_repeated_calls_are_deterministic() -> None:
    document = make_document("ABCDEFGHIJ")

    first_result = chunk_document(
        document,
        chunk_size=4,
        overlap=1,
    )
    second_result = chunk_document(
        document,
        chunk_size=4,
        overlap=1,
    )

    assert first_result == second_result


@pytest.mark.parametrize("chunk_size", [0, -1, -100])
def test_chunk_size_must_be_positive(
    chunk_size: int,
) -> None:
    document = make_document("ABC")

    with pytest.raises(
        ValueError,
        match="chunk_size must be positive",
    ):
        chunk_document(
            document,
            chunk_size=chunk_size,
            overlap=0,
        )


@pytest.mark.parametrize("overlap", [-1, -100])
def test_overlap_must_be_non_negative(
    overlap: int,
) -> None:
    document = make_document("ABC")

    with pytest.raises(
        ValueError,
        match="overlap must be non-negative",
    ):
        chunk_document(
            document,
            chunk_size=4,
            overlap=overlap,
        )


@pytest.mark.parametrize("overlap", [4, 5, 100])
def test_overlap_must_be_smaller_than_chunk_size(
    overlap: int,
) -> None:
    document = make_document("ABC")

    with pytest.raises(
        ValueError,
        match="overlap must be smaller than chunk_size",
    ):
        chunk_document(
            document,
            chunk_size=4,
            overlap=overlap,
        )
