import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from rag_prototype.domain import TextChunk
from rag_prototype.embedding import EmbeddedChunk, Embedding
from rag_prototype.store import RetrievedChunk

# nomic-embed-text (the Step 05 default) produces 768-dim vectors.
DEFAULT_DIMENSIONS = 768

SCHEMA_TEMPLATE = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id              BIGSERIAL PRIMARY KEY,
    source          TEXT        NOT NULL,
    position        INTEGER     NOT NULL,
    content         TEXT        NOT NULL,
    start_offset    INTEGER     NOT NULL,
    end_offset      INTEGER     NOT NULL,
    embedding_model TEXT        NOT NULL,
    embedding       VECTOR({dimensions}) NOT NULL
);
"""


def _validate_dimensions(dimensions: int) -> None:
    # This value is interpolated into DDL (a column type can't be a bound
    # %(param)s), so it must be a plain positive int — that guarantee is what
    # keeps the .format() below injection-safe. Note bool is an int subclass in
    # Python, so exclude it explicitly (VECTOR(True) is nonsense).
    if isinstance(dimensions, bool) or not isinstance(dimensions, int):
        raise ValueError("dimensions must be an int")
    if dimensions <= 0:
        raise ValueError("dimensions must be positive")


def create_schema(
    connection: psycopg.Connection, *, dimensions: int = DEFAULT_DIMENSIONS
) -> None:
    """Run the DDL: enable pgvector and create the chunks table. Idempotent."""
    _validate_dimensions(dimensions)
    connection.execute(SCHEMA_TEMPLATE.format(dimensions=dimensions))


class PgvectorStore:
    def __init__(
        self, connection: psycopg.Connection, *, dimensions: int = DEFAULT_DIMENSIONS
    ) -> None:
        _validate_dimensions(dimensions)
        self._conn = connection
        self._dimensions = dimensions
        register_vector(self._conn)

    def _check_embedding(self, embedding: Embedding) -> None:
        # A store holds vectors of exactly one width: you cannot mix vectors from
        # two different embedders. Fail early with a clear Python error instead of
        # a downstream Postgres dimension-mismatch.
        if len(embedding) != self._dimensions:
            raise ValueError(
                f"embedding has {len(embedding)} dimensions, "
                f"store expects {self._dimensions}"
            )

    def add(self, chunk: EmbeddedChunk) -> None:
        self._check_embedding(chunk.embedding)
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
        self._check_embedding(query)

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
