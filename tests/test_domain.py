import pytest

from rag_prototype.domain import TextChunk


def test_chunk_position_must_not_be_negative() -> None:
    with pytest.raises(
        ValueError,
        match="Position must not be negative",
    ):
        TextChunk(
            source="test.txt",
            position=-1,
            content="ABC",
            start_offset=0,
            end_offset=3,
        )


def test_chunk_offsets_must_match_content_length() -> None:
    with pytest.raises(
        ValueError,
        match="content length must match the offset range",
    ):
        TextChunk(
            source="test.txt",
            position=0,
            content="ABC",
            start_offset=0,
            end_offset=10,
        )
