# Step 03 — The deterministic fake embedder

> Builds on Step 02 (`Embedding`, `EmbeddedChunk`, `cosine_similarity`). We now
> have vectors and a way to compare them, but nothing that *turns text into
> vectors*. That's the embedder.

Before wiring a real model (LM Studio), we build a **fake** — and the distinction
matters:

- A **mock** records expectations ("I expect `embed` to be called once").
- A **fake** has *real, simplified behavior*: text in, a deterministic vector
  out. It lets us test the whole retrieval pipeline with zero network, zero
  model weights, and fully predictable results.

## Why not just random vectors?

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

## The `Embedder` seam

Define `Embedder` as a **Protocol** (structural typing) so the fake now, and the
LM Studio adapter later, are interchangeable without inheritance:

```python
class Embedder(Protocol):
    def embed(self, text: str) -> Embedding: ...
```

Keep behavior (`embedder.py`) separate from the value types (`embedding.py`).

## The task

Create `src/rag_prototype/embedder.py`:

1. An `Embedder` **Protocol** with `embed(self, text: str) -> Embedding`.
2. A `HashingEmbedder` class implementing it, with a fixed `dimensions`
   (constructor arg, sensible default e.g. 256).
3. Deterministic token-hashing: lowercase, split into word tokens, hash each
   token to a bucket, accumulate counts, return a `tuple[float, ...]` of length
   `dimensions`.

## Acceptance criteria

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

## Hints, not solutions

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

Deliver `embedder.py` + `tests/test_embedder.py`. Next is the in-memory vector
store (Step 04).
