# Step 05 — Real embeddings via an LM Studio adapter

> Builds on Step 03 (the `Embedder` Protocol). Until now the only embedder was a
> deterministic fake. Now we plug in a **real** embedding model — and the
> Protocol seam we designed pays off: the rest of the pipeline (chunker, store,
> cosine, demo) doesn't change at all.

This is the project's **first external dependency** — HTTP to a local model
server — so it's also the first place we think about network boundaries,
failure, and testing without hitting the real thing.

---

## 1. Setting up LM Studio

LM Studio runs local models behind an **OpenAI-compatible** HTTP API.

1. Install [LM Studio](https://lmstudio.ai/) and open it.
2. Download an **embedding** model (not a chat model). Good choices:
   - `text-embedding-nomic-embed-text-v1.5` (768 dims, fast, solid default)
   - or any BGE / E5 embedding model.
3. Open the **Developer / Local Server** tab, select the embedding model, and
   **Start Server**. Default address: `http://localhost:1234`.
4. Verify the endpoint from a terminal before writing any code:

   ```bash
   curl http://localhost:1234/v1/embeddings \
     -H "Content-Type: application/json" \
     -d '{"model": "text-embedding-nomic-embed-text-v1.5", "input": "hello world"}'
   ```

   You should get back JSON shaped like:

   ```json
   {
     "object": "list",
     "data": [
       { "object": "embedding", "index": 0, "embedding": [0.012, -0.07, ...] }
     ],
     "model": "text-embedding-nomic-embed-text-v1.5",
     "usage": { "prompt_tokens": 2, "total_tokens": 2 }
   }
   ```

   The vector lives at `data[0].embedding`. That's all we need.

---

## 2. Theory: adapting an external boundary

**The Protocol pays off.** `LMStudioEmbedder` only has to satisfy the same
contract as the fake: `embed(self, text: str) -> Embedding`. Anywhere an
`Embedder` is expected, it drops straight in — the store, the demo, everything.
This is *exactly* why we defined `Embedder` as a Protocol back in Step 03 instead
of hard-coding the hashing embedder.

**Real embeddings differ from the fake in ways that matter:**
- The **dimension is fixed by the model** (e.g. 768), not something you choose.
- Values are real floats, roughly unit-normalized — cosine similarity works
  unchanged.
- You **cannot mix** vectors from two different embedders in one store; they live
  in different spaces. (Same lesson as "indexing and querying must share the
  transform", now at the model level.)

**Fake vs. mock, revisited.** For the hashing embedder we built a *fake* — real,
deterministic behavior. To test *this* adapter we do the opposite: we **mock the
HTTP boundary**. We're not testing an embedding model (we don't own it); we're
testing that our adapter *sends the right request and correctly parses the
response*. Different job, different tool. `httpx.MockTransport` lets us do this
with zero network.

**Design for testability — inject the client.** If the embedder constructs its
own hidden `httpx.Client`, tests can't reach in. Accept an optional client so
tests can pass one wired to a `MockTransport`:

```python
def __init__(self, *, base_url=..., model=..., client: httpx.Client | None = None):
    self._client = client or httpx.Client()
```

This is the same seam idea as the Protocol, one level down.

---

## 3. The task

Create `src/rag_prototype/lmstudio.py`:

1. An `LMStudioEmbedder` class implementing the `Embedder` Protocol
   (`embed(self, text: str) -> Embedding`).
2. Constructor config as **instance state** (like `HashingEmbedder.dimensions`):
   `base_url` (default `http://localhost:1234/v1`), `model`, `timeout`, and an
   injectable `client: httpx.Client | None`.
3. `embed(text)` POSTs to `{base_url}/embeddings` with body
   `{"model": self.model, "input": text}`, then returns the parsed vector as a
   `tuple[float, ...]`.

## 4. Acceptance criteria

- Structurally satisfies `Embedder` (a `LMStudioEmbedder` is assignable to an
  `Embedder`-typed variable; mypy confirms).
- Sends the correct request: right URL, JSON body with `model` and `input`.
- Returns `tuple[float, ...]` parsed from `data[0].embedding`.
- **Empty / whitespace-only text** → `ValueError` (consistent with
  `HashingEmbedder` — same contract across embedders).
- **HTTP error** (non-2xx) → surfaces as a clear, adapter-level error, not a raw
  leak. Decide: a small custom exception (e.g. `EmbeddingError`) wrapping it, or
  let `httpx.HTTPStatusError` propagate — and justify.
- **Malformed response** (missing `data`, empty list) → a clear error, not a bare
  `KeyError` / `IndexError`.
- Unit tests use `httpx.MockTransport` — **no real network**. Cover: happy path,
  empty text, HTTP 500, malformed body.
- *(Optional)* one integration test hitting real LM Studio, marked
  `@pytest.mark.integration` and skipped unless the server is up.
- Fully typed; `ruff`, `mypy`, `pytest` green.

## 5. Hints, not solutions

- **MockTransport shape:**

  ```python
  def handler(request: httpx.Request) -> httpx.Response:
      return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2, 0.3]}]})

  client = httpx.Client(transport=httpx.MockTransport(handler))
  embedder = LMStudioEmbedder(client=client)
  ```

  The handler can also *assert* on the outgoing request (URL, `request.json()`)
  to prove you send the right thing.

- `response.raise_for_status()` turns a non-2xx into `httpx.HTTPStatusError` —
  catch it where you want to wrap it.
- Parse defensively: check `data` exists and is non-empty *before* `[0]`, so a
  weird response gives your error, not Python's.
- A tiny custom `EmbeddingError(Exception)` lets callers depend on your
  abstraction instead of on `httpx` — worth considering.
- For the optional integration test, register the marker in `pyproject.toml`
  (`[tool.pytest.ini_options] markers = ["integration: needs a live LM Studio"]`)
  and skip when a connection is refused.
