import pytest

from rag_prototype.domain import TextChunk
from rag_prototype.embedding import EmbeddedChunk
from rag_prototype.embedder import HashingEmbedder
from rag_prototype.store import InMemoryVectorStore


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def store() -> InMemoryVectorStore:
    return InMemoryVectorStore()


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


def test_search_on_empty_store_returns_empty_list(
    embedder: HashingEmbedder,
    store: InMemoryVectorStore,
) -> None:
    embedded_chunk = make_embedded_chunk(embedder, "This is a chunk")

    assert store.search(embedded_chunk.embedding, 1) == []


def test_results_are_sorted_by_score_descending(
    embedder: HashingEmbedder,
    store: InMemoryVectorStore,
) -> None:
    query = embedder.embed("python programming language")

    most = make_embedded_chunk(embedder, "python programming language tutorial")
    some = make_embedded_chunk(embedder, "python language")
    none = make_embedded_chunk(embedder, "italian pasta recipes")

    store.add(none)
    store.add(most)
    store.add(some)

    results = store.search(query, 3)

    assert [r.embed_chunk for r in results] == [most, some, none]

def test_search_returns_at_most_k_results(
    embedder: HashingEmbedder,
    store: InMemoryVectorStore,
) -> None:
    query = embedder.embed("python programming language")

    most = make_embedded_chunk(embedder, "python programming language tutorial")
    some = make_embedded_chunk(embedder, "python language")
    none = make_embedded_chunk(embedder, "italian pasta recipes")

    store.add(none)
    store.add(most)
    store.add(some)

    k = 1
    results = store.search(query, k)

    assert len(results) == k


def test_k_larger_than_store_returns_everything(
    embedder: HashingEmbedder,
    store: InMemoryVectorStore,
) -> None:
    query = embedder.embed("python programming language")

    chunk1 = make_embedded_chunk(embedder, "python programming language tutorial")
    chunk2 = make_embedded_chunk(embedder, "python language")
    chunk3 = make_embedded_chunk(embedder, "italian pasta recipes")

    store.add(chunk1)
    store.add(chunk2)
    store.add(chunk3)

    k = 5
    results = store.search(query, k)

    assert len(results) == 3


@pytest.mark.parametrize("k", [0, -1])
def test_non_positive_k_is_rejected(
    embedder: HashingEmbedder,
    store: InMemoryVectorStore,
    k: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="number of results must be positive"
    ):
        store.search(embedder.embed("a query"), k)


def test_exact_text_query_ranks_its_own_chunk_first(
    embedder: HashingEmbedder,
    store: InMemoryVectorStore,
) -> None:
    query = embedder.embed("python programming language")

    chunk1 = make_embedded_chunk(embedder, "python programming language")
    chunk2 = make_embedded_chunk(embedder, "python language")
    chunk3 = make_embedded_chunk(embedder, "italian pasta recipes")

    store.add(chunk3)
    store.add(chunk2)
    store.add(chunk1)

    results = store.search(query, 3)

    assert results[0].embed_chunk == chunk1


def test_related_query_outranks_unrelated_chunk(
    embedder: HashingEmbedder,
    store: InMemoryVectorStore,
) -> None:
    query = embedder.embed("ruby tooling")

    related = make_embedded_chunk(embedder, "ruby debugging tools")
    unrelated = make_embedded_chunk(embedder, "creating the perfect ring when the ruby stone shines")


    store.add(unrelated)
    store.add(related)

    results = store.search(query, 3)

    assert [r.embed_chunk for r in results] == [related, unrelated]
