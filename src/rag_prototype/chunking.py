from rag_prototype.domain import Document, TextChunk


def chunk_document(
    document: Document, *, chunk_size: int, overlap: int
) -> list[TextChunk]:
    # check invariants
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0:
        raise ValueError("overlap must be non-negative")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    if not document.content:
        return []

    text = document.content
    # initialize list of chunks
    chunks: list[TextChunk] = []
    # pointer for the whole document
    doc_ptr = 0
    # index for chunks
    position = 0

    # read content and create chunks
    while doc_ptr < len(text):
        # check we are not overflowing
        end = min(doc_ptr + chunk_size, len(text))

        # Get the content
        content = text[doc_ptr:end]
        chunks.append(
            TextChunk(
                source=document.source,
                position=position,
                content=content,
                start_offset=doc_ptr,
                end_offset=end,
            )
        )

        # Once a chunk reaches the document end, the loop stops instead of
        # calculating another overlapping start
        if end >= len(text):
            break

        # compute new positions for next iteration
        doc_ptr = end - overlap
        position += 1

    return chunks
