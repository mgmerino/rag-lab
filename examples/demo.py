"""End-to-end retrieval demo — the whole pipeline in one runnable file.

    Document → chunk → embed → store → query → ranked results

Run it with:  uv run python examples/demo.py

Everything here is the in-memory, framework-free machinery built so far: a
deterministic fake embedder (feature hashing) and a linear-scan vector store.
No network, no model weights — the retrieval is fully reproducible.
"""

from rag_prototype.chunking import chunk_document
from rag_prototype.domain import Document
from rag_prototype.embedder import HashingEmbedder
from rag_prototype.embedding import EmbeddedChunk
from rag_prototype.store import InMemoryVectorStore

# A tiny corpus of clearly-different topics, so retrieval is visibly meaningful.
CORPUS = [
    Document(
        source="python.md",
        content=(
            "Python uses the built-in breakpoint function to drop into the pdb "
            "debugger. You can also run pytest with the pdb flag to inspect a "
            "failing test at the point it broke."
        ),
    ),
    Document(
        source="ruby.md",
        content=(
            "Ruby developers reach for the debugger gem or pry to set "
            "breakpoints and inspect running code. Binding pry pauses execution "
            "and opens an interactive console."
        ),
    ),
    Document(
        source="pasta.md",
        content=(
            "To cook pasta, boil salted water, add the pasta, and simmer until "
            "al dente. Drain and toss with olive oil, garlic, and fresh basil."
        ),
    ),
]

CHUNK_SIZE = 120
OVERLAP = 20
TOP_K = 3


def build_store(embedder: HashingEmbedder) -> InMemoryVectorStore:
    """Index the corpus: chunk each document, embed each chunk, store it."""
    store = InMemoryVectorStore()
    for document in CORPUS:
        for chunk in chunk_document(document, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
            embedded = EmbeddedChunk(
                chunk=chunk,
                embedding=embedder.embed(chunk.content),
                embedding_model="hashing",
            )
            store.add(embedded)
    return store


def run_query(embedder: HashingEmbedder, store: InMemoryVectorStore, question: str) -> None:
    """Embed a question, retrieve the top-k chunks, and print them ranked."""
    results = store.search(embedder.embed(question), TOP_K)

    print(f"\n❓ {question}")
    for rank, result in enumerate(results, start=1):
        chunk = result.embed_chunk.chunk
        preview = chunk.content.strip().replace("\n", " ")
        print(f"  {rank}. [{result.score:.3f}] ({chunk.source}) {preview}")


def main() -> None:
    embedder = HashingEmbedder()
    store = build_store(embedder)
    print(f"Indexed {len(store.chunks)} chunks from {len(CORPUS)} documents.")

    run_query(embedder, store, "how do I set a breakpoint in python?")
    run_query(embedder, store, "pausing ruby code with pry")
    run_query(embedder, store, "what herbs go with pasta?")


if __name__ == "__main__":
    main()
