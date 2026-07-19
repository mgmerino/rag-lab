import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from rag_prototype.domain import TextChunk
from rag_prototype.embedding import EmbeddedChunk, Embedding
from rag_prototype.store import RetrievedChunk

CREATE_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id              BIGSERIAL PRIMARY KEY,
    source          TEXT        NOT NULL,
    position        INTEGER     NOT NULL,
    content         TEXT        NOT NULL,
    start_offset    INTEGER     NOT NULL,
    end_offset      INTEGER     NOT NULL,
    embedding_model TEXT        NOT NULL,
    embedding       VECTOR(768) NOT NULL
);
"""


def create_schema(connection: psycopg.Connection) -> None:
    """Run the DDL: enable pgvector and create the chunks table. Idempotent."""
    connection.execute(CREATE_SCHEMA)


class PgvectorStore:
    def __init__(self, connection: psycopg.Connection) -> None:
        self._conn = connection
        register_vector(self._conn)

    def add(self, chunk: EmbeddedChunk) -> None:
        text_chunk = chunk.chunk
        self._conn.execute(
            """
            INSERT INTO chunks
                (source, position, content, start_offset, end_offset,
                 embedding_model, embedding)
            VALUES
                (%(source)s, %(position)s, %(content)s, %(start_offset)s,
                 %(end_offset)s, %(embedding_model)s, %(embedding)s)
            """,
            {
                "source": text_chunk.source,
                "position": text_chunk.position,
                "content": text_chunk.content,
                "start_offset": text_chunk.start_offset,
                "end_offset": text_chunk.end_offset,
                "embedding_model": chunk.embedding_model,
                # pgvector's adapter serializes list/ndarray, not tuple.
                "embedding": list(chunk.embedding),
            },
        )

    def search(self, query: Embedding, k: int) -> list[RetrievedChunk]:
        if k <= 0:
            raise ValueError("number of results must be positive")

        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT source, position, content, start_offset, end_offset,
                       embedding_model, embedding,
                       embedding <=> %(query)s::vector AS distance
                FROM chunks
                ORDER BY embedding <=> %(query)s::vector
                LIMIT %(k)s
                """,
                {"query": list(query), "k": k},
            )
            rows = cur.fetchall()

        retrieved_chunks: list[RetrievedChunk] = []
        for row in rows:
            text_chunk = TextChunk(
                source=row["source"],
                position=row["position"],
                content=row["content"],
                start_offset=row["start_offset"],
                end_offset=row["end_offset"],
            )
            embedded_chunk = EmbeddedChunk(
                text_chunk,
                tuple(row["embedding"].to_list()),
                row["embedding_model"],
            )
            score = 1 - row["distance"]
            retrieved_chunks.append(RetrievedChunk(embedded_chunk, score))

        return retrieved_chunks
