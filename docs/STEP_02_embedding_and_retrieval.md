# Step 02 — In-Memory Embedding & Retrieval

> Phase goal: build an entirely in-memory embedding and retrieval system, one
> small, typed, testable slice at a time.

The pipeline so far (`Document → TextChunk`) now extends into vector space:

```
TextChunk ──(embedder)──► EmbeddedChunk ──(store)──► [in-memory index]
                                                          │
Query string ──(embedder)──► Embedding ──(retriever)──────┘──► [RetrievedChunk, ...]
```

---

## 1. The new types and their lifecycle

**`Embedding`** — A single point in vector space: an ordered sequence of floats
(e.g. `[0.12, -0.7, 0.33, ...]`). It carries *no* identity — it doesn't know
which chunk or query produced it. Its whole job is to be comparable to other
embeddings via a distance/similarity function. Lifecycle: produced by the
embedder, consumed by the similarity function. Ephemeral.

**`EmbeddedChunk`** — The marriage of a `TextChunk` (the evidence) with its
`Embedding` (the searchable key). This is what lives in the store long-term.
Analogy: in a DB, the `Embedding` is the *indexed column* and the `TextChunk`
is the *row payload* you actually return. You search on the vector, but you
hand back the text.

**`RetrievedChunk`** — A search *result*: an `EmbeddedChunk` (or just its
`TextChunk`) plus the *score* explaining why it was retrieved. The score only
has meaning relative to one specific query, which is why it does **not** belong
on `EmbeddedChunk`. Lifecycle: born at query time, returned to the caller,
discarded. Ephemeral — like a Rails `ActiveRecord::Relation` row decorated with
a computed `rank`.

**an embedder** — A *behavior*, not data: `something → Embedding`. Two
conceptual methods: embed a chunk (indexing time) and embed a query (search
time). Crucially they must be the *same model / same function*, or the vectors
live in incompatible spaces and similarity is meaningless. This is your first
real *seam* for swapping implementations (fake now, LM Studio later).

**a vector repository / retriever** — Also behavior + state. `add(EmbeddedChunk)`
at indexing time; `search(query_embedding, k) → list[RetrievedChunk]` at query
time. It owns the collection and the similarity computation. In-memory now,
pgvector later — the interface should not change.

---

## 2. Dataclass? Alias? Protocol? Plain class?

This maps almost one-to-one onto the data-vs-behavior split:

| Type | Choice | Why |
|---|---|---|
| `Embedding` | **type alias**: `Embedding = tuple[float, ...]` | Pure value with no invariants worth a class *yet*. A `tuple` is immutable and hashable (contrast: `list` isn't). An alias documents intent with zero runtime cost. No real Ruby equivalent — it's a compile-time-only label. |
| `EmbeddedChunk` | **frozen dataclass** | Pure data bundling two values; immutable like `TextChunk`. Maybe a `__post_init__` invariant: `len(embedding) > 0`. |
| `RetrievedChunk` | **frozen dataclass** | Data + a `score: float`. |
| embedder | **Protocol** | Swap fake ↔ real without inheritance. Protocols are *structural* typing — "if it has this method shape, it qualifies." Closest Ruby analog: duck typing, but checked statically by mypy. No `implements`/`extends` needed. |
| retriever | **Protocol** for the interface, an **ordinary class** for the in-memory impl | The class holds mutable state (the list of chunks); the Protocol defines the contract pgvector will later satisfy. |

Ruby contrast worth internalizing: in Ruby you'd reach for a module / duck
typing and trust tests. In typed Python, `Protocol` gives you duck typing *and*
a mypy guarantee that fake and real embedder are interchangeable. That's the
payoff for the extra ceremony.

Don't build all of these at once — see the exercise below.

---

## 3. Cosine similarity

**Intuition:** it measures the *angle* between two vectors, ignoring their
length. Two chunks about the same topic point in roughly the same direction
even if one is longer/"louder." We care about direction (meaning), not
magnitude (intensity).

**Math:**

$$\text{cos}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\| \, \|\mathbf{b}\|} = \frac{\sum_i a_i b_i}{\sqrt{\sum_i a_i^2}\,\sqrt{\sum_i b_i^2}}$$

- **Numerator — dot product:** multiply component-wise, sum. Large when the
  vectors are big *in the same components*.
- **Denominator — the two magnitudes (L2 norms):** divides out length,
  normalizing the result.

**Range:** `-1` (opposite) → `0` (orthogonal/unrelated) → `1` (identical
direction). For text embeddings you'll mostly see `0..1`.

**Edge case you must decide on:** a zero vector has magnitude 0 → division by
zero. Decide now what `cosine([0,0,0], x)` should do (raise? return `0.0`?).
This is exactly the kind of invariant you've guarded in `TextChunk.__post_init__`.

> **Sharpening hint:** think about *who* produces a zero vector. Your fake
> embedder could plausibly emit one for an empty-ish input; a real embedding
> model essentially never will. So the real question is: "is a zero vector a bug
> in my embedder, or a legitimate value I should tolerate?" That framing usually
> points to a clear answer. Whatever you pick, record the *why* (comment or
> commit message).

---

## 4. Next exercise (only this one)

**Scope: the value types + cosine similarity. No embedder, no store yet.** Small,
pure, fully testable — the same disciplined slice you did for the chunker.

Create `src/rag_prototype/embedding.py` containing:

1. A type alias `Embedding` for an immutable float sequence.
2. A frozen dataclass `EmbeddedChunk` bundling a `TextChunk` and an `Embedding`,
   with at least one guarded invariant.
3. A pure function `cosine_similarity(a: Embedding, b: Embedding) -> float`.

### Acceptance criteria

- `cosine_similarity` is a free function (no class), fully typed, no external
  deps — standard library `math` only.
- Identical vectors → `1.0` (allow float tolerance in the test).
- Orthogonal vectors (e.g. `(1,0)` and `(0,1)`) → `0.0`.
- Opposite vectors → `-1.0`.
- Mismatched dimensions (`len(a) != len(b)`) raises `ValueError` — you cannot
  compare vectors from different spaces.
- The zero-vector case has *defined, tested* behavior (you choose raise vs.
  `0.0`; justify it).
- `EmbeddedChunk` rejects an empty embedding.
- Tests in `tests/test_embedding.py` covering every bullet above, plus a
  determinism check.

**Deliberately deferred to the next exercise:** the fake embedder and the vector
store. Resist pulling them in.

### Hints, not solutions

- `sum(x * y for x, y in zip(a, b))` is the idiomatic dot product. Note `zip`
  stops at the shorter sequence — which is exactly *why* you must length-check
  first, or you'd silently compare mismatched vectors.
- `math.sqrt`, or look at `math.dist` / `math.hypot` and decide if they help or
  obscure.
- `math.isclose` is your friend in the tests for float comparisons.

Run `ruff`, `mypy`, and `pytest` before review so we focus on design, not
mechanics.

---

## 5. Next exercise — the deterministic fake embedder

We now have vectors and a way to compare them, but nothing that *turns text into
vectors*. That's the embedder. Before wiring a real model (LM Studio), we build a
**fake** — and the distinction matters:

- A **mock** records expectations ("I expect `embed` to be called once").
- A **fake** has *real, simplified behavior*: text in, a deterministic vector
  out. It lets us test the whole retrieval pipeline with zero network, zero
  model weights, and fully predictable results.

### Why not just random vectors?

A fake that hashes text into random noise is deterministic but **semantically
useless**: two sentences about the same topic would get unrelated vectors, so a
retrieval test could only ever assert "querying with the *exact* stored text
finds it." We want more — we want *lexical overlap* to produce *higher cosine
similarity*, so retrieval tests can assert something meaningful ("a query
sharing words with chunk A retrieves A, not the unrelated chunk B").

The classic technique is **feature hashing (the hashing trick)**: fix a
dimensionality `d`; for each token in the text, hash the token to a bucket in
`[0, d)` and increment that bucket. Texts sharing tokens land weight in the same
buckets → their vectors point in similar directions → higher cosine similarity.
It's a crude bag-of-words, but it's *real, explainable* behavior.

### The `Embedder` seam

Define `Embedder` as a **Protocol** (structural typing) so the fake now, and the
LM Studio adapter later, are interchangeable without inheritance:

```python
class Embedder(Protocol):
    def embed(self, text: str) -> Embedding: ...
```

Keep behavior (`embedder.py`) separate from the value types (`embedding.py`).

### The task

Create `src/rag_prototype/embedder.py`:

1. An `Embedder` **Protocol** with `embed(self, text: str) -> Embedding`.
2. A `HashingEmbedder` class implementing it, with a fixed `dimensions`
   (constructor arg, sensible default e.g. 256).
3. Deterministic token-hashing: lowercase, split into word tokens, hash each
   token to a bucket, accumulate counts, return a `tuple[float, ...]` of length
   `dimensions`.

### Acceptance criteria

- Same text → **identical** embedding, and — critically — *stable across
  separate Python processes*, not just within one run.
- Every embedding has length exactly `dimensions`.
- Two texts sharing tokens → `cosine_similarity > 0`; two texts with disjoint
  vocabularies → `cosine_similarity == approx(0)`.
- Empty text (or text with no tokens) → decide and *justify* the behavior.
  (Hint: recall that `cosine_similarity` and `EmbeddedChunk` both reject the
  zero vector — what does that imply about returning one here?)
- Non-empty text with at least one token never yields a zero vector.
- Fully typed; passes `ruff`, `mypy`, `pytest`.
- Tests in `tests/test_embedder.py` covering every bullet.

### Hints, not solutions

- **Trap:** Python's built-in `hash()` for `str` is *randomized per process*
  (via `PYTHONHASHSEED`). A determinism test that calls `embed` twice in one
  process will pass while the embedder is secretly non-reproducible across runs.
  Think about which hash function gives you cross-process stability. (Look at
  `hashlib`.) Ruby's `String#hash` has the exact same per-process-seed gotcha.
- Tokenizing can start dead simple — `text.lower().split()` — and get fancier
  (`re.findall(r"\w+", ...)`) only if a test demands it. Don't over-engineer.
- `bucket = int.from_bytes(hashlib.sha256(token.encode()).digest()) % dimensions`
  is one way to get a stable bucket index — but understand each step rather than
  pasting it.

Deliver `embedder.py` + `tests/test_embedder.py` and I'll review before we build
the in-memory vector store.

---

## 6. Phase roadmap (where this is going)

- [x] In-memory value types + cosine similarity
- [ ] In-memory deterministic fake embedder  ← **this exercise**
- [ ] In-memory vector store + retrieval tests
- [ ] Real LM Studio embedding adapter
- [ ] Persistent PostgreSQL/pgvector storage
- [ ] FastAPI boundary with Pydantic request/response models
- [ ] RAG answer generation and evaluation
- [ ] Pydantic AI tools and agent workflows
