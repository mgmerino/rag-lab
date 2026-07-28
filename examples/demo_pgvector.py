"""Fully-real retrieval demo — LM Studio embeddings, persisted in pgvector.

    Document → chunk → embed (LM Studio) → PgvectorStore → query → ranked results

Run it with:  uv run python examples/demo_pgvector.py

Where demo.py is the all-fake, zero-setup path (feature-hashing embedder +
in-memory store), this is the all-real one: genuine embeddings from a running
LM Studio, stored in a live pgvector Postgres. Both are hard requirements here;
the script exits with a hint if either is unreachable.

Configure via environment (defaults in parentheses):
    DATABASE_URL     (postgresql://rag:rag@localhost:5432/rag)
    LM_STUDIO_URL    (http://localhost:1234/v1)   — point at your LM Studio host
    LM_STUDIO_MODEL  (nomic-embed-text)

The corpus, chunk sizing, and queries are imported from demo.py — only the
embedder and store change. That is the Embedder + VectorStore Protocols paying
off: swap both real backends in, the pipeline in between doesn't move.
"""

import os

import httpx
import psycopg
from demo import CHUNK_SIZE, CORPUS, OVERLAP, TOP_K

from rag_prototype.chunking import chunk_document
from rag_prototype.embedding import EmbeddedChunk
from rag_prototype.lmstudio import EmbeddingError, LMStudioEmbedder
from rag_prototype.pgvector_store import PgvectorStore, create_schema

DSN = os.environ.get("DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag")
LM_STUDIO_URL = os.environ.get("LM_STUDIO_URL", "http://localhost:1234/v1")
LM_STUDIO_MODEL = os.environ.get("LM_STUDIO_MODEL", "nomic-embed-text")


def build_embedder() -> LMStudioEmbedder:
    embedder = LMStudioEmbedder(model=LM_STUDIO_MODEL)
    embedder.base_url = LM_STUDIO_URL  # override the localhost default per env
    return embedder


def build_store(embedder: LMStudioEmbedder, store: PgvectorStore) -> None:
    """Index the corpus: chunk each document, embed each chunk, store it."""
    for document in CORPUS:
        for chunk in chunk_document(document, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
            store.add(
                EmbeddedChunk(
                    chunk=chunk,
                    embedding=embedder.embed(chunk.content),
                    embedding_model=embedder.model,
                )
            )


def run_query(embedder: LMStudioEmbedder, store: PgvectorStore, question: str) -> None:
    """Embed a question, retrieve the top-k chunks, and print them ranked."""
    results = store.search(embedder.embed(question), TOP_K)

    print(f"\n❓ {question}")
    for rank, result in enumerate(results, start=1):
        chunk = result.embed_chunk.chunk
        preview = chunk.content.strip().replace("\n", " ")
        print(f"  {rank}. [{result.score:.3f}] ({chunk.source}) {preview}")


def main() -> None:
    embedder = build_embedder()

    try:
        connection = psycopg.connect(DSN)
    except psycopg.OperationalError:
        print(
            f"No pgvector database reachable at {DSN}.\n"
            "Start one first (see docs/STEP_06_pgvector_store.md), e.g.:\n"
            "  docker run -d --name rag-pg -e POSTGRES_PASSWORD=rag "
            "-e POSTGRES_USER=rag -e POSTGRES_DB=rag -p 5432:5432 "
            "pgvector/pgvector:pg17"
        )
        raise SystemExit(1) from None

    # The connection context manager commits on clean exit and closes the socket.
    with connection as conn:
        # Probe the model's real embedding dimension instead of assuming 768 —
        # different models produce different widths. This one throwaway call
        # doubles as the "is LM Studio reachable?" check.
        try:
            dimensions = len(embedder.embed("dimension probe"))
        except (httpx.RequestError, EmbeddingError) as exc:
            print(
                f"Could not reach LM Studio at {LM_STUDIO_URL} "
                f"(model {LM_STUDIO_MODEL!r}): {exc}\n"
                "Set LM_STUDIO_URL / LM_STUDIO_MODEL, and make sure the model is "
                "loaded and serving."
            )
            raise SystemExit(1) from None

        # Rebuild the table at the probed dimension so the demo works with any
        # model, even if a previous run used a different one.
        conn.execute("DROP TABLE IF EXISTS chunks")
        create_schema(conn, dimensions=dimensions)

        store = PgvectorStore(conn, dimensions=dimensions)
        build_store(embedder, store)

        row = conn.execute("SELECT count(*) FROM chunks").fetchone()
        count = row[0] if row else 0
        print(
            f"Indexed {count} chunks from {len(CORPUS)} documents "
            f"({LM_STUDIO_MODEL}, {dimensions}-dim, persisted to pgvector)."
        )

        run_query(embedder, store, "how do I set a breakpoint in python?")
        run_query(embedder, store, "pausing ruby code with pry")
        run_query(embedder, store, "what herbs go with pasta?")


if __name__ == "__main__":
    main()
