# Step 04 — In-Memory Vector Store (the retrieval core)

> Builds on Step 02 (`Embedding`, `EmbeddedChunk`, `cosine_similarity`) and
> Step 03 (`HashingEmbedder`). This is the piece that ties them into a working,
> demoable retrieval loop.

## Where this sits in the pipeline

```
documents → chunk → embed → STORE                 (indexing time)
query → embed → STORE.search(k) → ranked chunks    (query time)
```

Everything so far exists to feed this. When it works, you have an end-to-end
in-memory RAG retrieval core.

## The two responsibilities

A vector store does exactly two things:

1. **`add`** — accept an `EmbeddedChunk` and remember it (indexing time).
2. **`search`** — given a query `Embedding` and a count `k`, compare it against
   every stored embedding, and return the `k` most similar chunks, **ranked**,
   each carrying its score (query time).

In-memory now (a plain list + a linear scan), pgvector later — but the
*interface* must not change, which is why it also gets a Protocol.

## One new value type: `RetrievedChunk`

A search *result* — an `EmbeddedChunk` (or its `TextChunk`) plus the `score`
that explains why it ranked where it did. The score only means something
relative to one query, which is why it lives here and not on `EmbeddedChunk`.
A frozen dataclass, next to the other value types in `embedding.py`.

## The task

Create `src/rag_prototype/retrieval.py` (or `store.py` — your call):

1. A `RetrievedChunk` frozen dataclass (an `EmbeddedChunk` + `score: float`) —
   or add it to `embedding.py`.
2. A `VectorStore` **Protocol**: `add(self, chunk: EmbeddedChunk) -> None` and
   `search(self, query: Embedding, k: int) -> list[RetrievedChunk]`.
3. An `InMemoryVectorStore` implementing it, holding a list of `EmbeddedChunk`
   and doing a linear scan with `cosine_similarity` at query time.

## Acceptance criteria

- `search` returns **at most `k`** results, sorted by score **descending**
  (most similar first).
- The chunk whose text the query was built from ranks **first** when that exact
  text is embedded and searched.
- A topically-related query outranks an unrelated chunk (compose it with your
  `HashingEmbedder` — this is the payoff test).
- `search` on an **empty store** returns `[]` (doesn't crash).
- Decide and test the behavior when `k <= 0`, and when `k` exceeds the number of
  stored chunks (return everything, or raise? justify).
- Fully typed; passes `ruff`, `mypy`, `pytest`.
- Tests in `tests/test_retrieval.py` covering every bullet, using the real
  `HashingEmbedder` end-to-end for at least the ranking tests.

## Hints, not solutions

- Sorting: `sorted(results, key=lambda r: r.score, reverse=True)` — or learn
  `heapq.nlargest(k, ...)` if you want top-`k` without a full sort (nice to
  *mention* in an interview; a full sort is perfectly fine at this scale).
- "Top `k`" is just a slice: `[:k]` after sorting.
- Keep `add` dumb — just append. Resist indexing tricks; the whole point of
  starting in-memory is that the naive linear scan is obviously correct, and you
  swap it for pgvector's ANN index *later*, behind the same Protocol.
- Think about whether `search` should embed the query itself or receive an
  already-embedded query. (Which keeps the store's single responsibility
  cleaner?)

After this you have a complete, demoable in-memory RAG retrieval core — the
Friday milestone.
