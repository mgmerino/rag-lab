import os
from collections.abc import Iterator

import psycopg
import pytest

from rag_prototype.domain import TextChunk
from rag_prototype.embedder import HashingEmbedder
from rag_prototype.embedding import EmbeddedChunk
from rag_prototype.pgvector_store import PgvectorStore, create_schema
from rag_prototype.store import InMemoryVectorStore

# Override with DATABASE_URL to point at a different pgvector instance.
DSN = os.environ.get("DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag")

# Must match VECTOR(768) in the schema. HashingEmbedder defaults to 256, so we
# widen it here: a store's column dimension and its embedder must agree.
EMBEDDING_DIM = 768

pytestmark = pytest.mark.integration


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder(dimensions=EMBEDDING_DIM)


@pytest.fixture
def pg_store() -> Iterator[PgvectorStore]:
    """Connect, build the schema, yield the store, then roll everything back.

    Transaction-per-test: psycopg opens an implicit transaction, so creating the
    schema and every insert live in it. The final rollback undoes all of it, so
    tests never pollute each other. Skips cleanly if no database is reachable.
    """
    try:
        conn = psycopg.connect(DSN)
    except psycopg.OperationalError:
        pytest.skip(f"no pgvector database reachable at {DSN}")

    try:
        create_schema(conn, dimensions=EMBEDDING_DIM)
        yield PgvectorStore(conn, dimensions=EMBEDDING_DIM)
    finally:
        conn.rollback()
        conn.close()


def make_embedded_chunk(
    embedder: HashingEmbedder,
    content: str,
    *,
    position: int = 0,
    source: str = "test.txt",
) -> EmbeddedChunk:
    """Build an EmbeddedChunk end-to-end from real text, using the real embedder."""
    chunk = TextChunk(
        source=source,
        position=position,
        content=content,
        start_offset=0,
        end_offset=len(content),
    )
    return EmbeddedChunk(
        chunk=chunk,
        embedding=embedder.embed(content),
        embedding_model="hashing",
    )


def test_add_then_search_roundtrips_all_fields(
    embedder: HashingEmbedder,
    pg_store: PgvectorStore,
) -> None:
    original = make_embedded_chunk(embedder, "python programming language")

    pg_store.add(original)
    results = pg_store.search(original.embedding, k=1)

    assert len(results) == 1
    retrieved = results[0].embed_chunk
    # Every field survives the round-trip through Postgres.
    assert retrieved.chunk == original.chunk
    assert retrieved.embedding_model == original.embedding_model
    assert retrieved.embedding == original.embedding
    # Exact-match query => cosine distance ~0 => similarity ~1.0.
    assert results[0].score == pytest.approx(1.0)


def test_ranking_agrees_with_in_memory_store(
    embedder: HashingEmbedder,
    pg_store: PgvectorStore,
) -> None:
    query = embedder.embed("python programming language")

    most = make_embedded_chunk(embedder, "python programming language tutorial")
    some = make_embedded_chunk(embedder, "python language")
    none = make_embedded_chunk(embedder, "italian pasta recipes")

    in_memory = InMemoryVectorStore()
    for chunk in (none, most, some):
        pg_store.add(chunk)
        in_memory.add(chunk)

    pg_ranking = [r.embed_chunk for r in pg_store.search(query, k=3)]
    mem_ranking = [r.embed_chunk for r in in_memory.search(query, k=3)]

    assert pg_ranking == mem_ranking


def test_add_rejects_embedding_of_wrong_dimension(
    pg_store: PgvectorStore,
) -> None:
    # A store built for EMBEDDING_DIM must refuse a vector from a different model.
    wrong = HashingEmbedder(dimensions=EMBEDDING_DIM // 2)
    chunk = make_embedded_chunk(wrong, "python programming language")

    with pytest.raises(ValueError, match="dimensions"):
        pg_store.add(chunk)

def test_search_returns_at_most_k(
    embedder: HashingEmbedder,
    pg_store: PgvectorStore,
) -> None:
    query = embedder.embed("python programming language")

    chunk1 = make_embedded_chunk(embedder, "python programming language")
    chunk2 = make_embedded_chunk(embedder, "python language")
    chunk3 = make_embedded_chunk(embedder, "python dataclass")

    pg_store.add(chunk1)
    pg_store.add(chunk2)
    pg_store.add(chunk3)

    results = pg_store.search(query, k=1)

    assert len(results) == 1


@pytest.mark.parametrize("limit", [0, -1])
def test_non_positive_k_is_rejected(
    embedder: HashingEmbedder,
    pg_store: PgvectorStore,
    limit: int
) -> None:
    query = embedder.embed("a query")

    with pytest.raises(ValueError, match="number of results must be positive"):
        pg_store.search(query, k=limit)

def test_exact_text_query_ranks_its_own_chunk_first(
    embedder: HashingEmbedder,
    pg_store: PgvectorStore,
) -> None:
    query = embedder.embed("python programming language")

    chunk_from_query = make_embedded_chunk(embedder, "python programming language")
    chunk2 = make_embedded_chunk(embedder, "python language")
    chunk3 = make_embedded_chunk(embedder, "italian pasta recipes")

    pg_store.add(chunk3)
    pg_store.add(chunk2)
    pg_store.add(chunk_from_query)

    results = pg_store.search(query, 3)

    assert results[0].embed_chunk == chunk_from_query
