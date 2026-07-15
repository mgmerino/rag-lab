from dataclasses import dataclass, field

@dataclass
class Document:
    source: str
    content: str
    metadata: dict[str, str] = field(default_factory=dict)

@dataclass(frozen=True)
class TextChunk:
    source: str
    position: int
    content: str
    start_offset: int
    end_offset: int

    def __post_init__(self) -> None:
        if not self.source:
            raise ValueError("Source must not be empty")

        if self.position < 0:
            raise ValueError("Position must not be negative")

        if not self.content:
            raise ValueError("content must not be empty")

        if self.start_offset < 0:
            raise ValueError("start_offset must not be negative")

        if self.end_offset <= self.start_offset:
            raise ValueError(
                "end_offset must be greater than start_offset"
            )

        if len(self.content) != self.end_offset - self.start_offset:
            raise ValueError(
                "content length must match the offset range"
            )
