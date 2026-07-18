# Step 06 — Persistent storage with PostgreSQL + pgvector

> Builds on Step 04 (the `VectorStore` Protocol) and Step 05 (real embeddings).
> Until now the store was a Python list scanned linearly. Now we make it
> **durable** — vectors survive process restarts — and we push similarity search
> down into the database. The `VectorStore` seam pays off exactly like the
> `Embedder` seam did: the rest of the pipeline doesn't change.

This is the project's **first database** — the first place we think about
schemas, connections, SQL, and the fact that the similarity math can live
somewhere other than Python.

---

## 1. Setting up Postgres + pgvector

[pgvector](https://github.com/pgvector/pgvector) is a Postgres **extension** that
adds a `vector` column type and nearest-neighbour search operators. The easiest
way to get a Postgres that already has it compiled in is the official image:

```bash
docker run -d --name rag-pg \
  -e POSTGRES_PASSWORD=rag \
  -e POSTGRES_USER=rag \
  -e POSTGRES_DB=rag \
  -p 5432:5432 \
  pgvector/pgvector:pg17
```

Then enable the extension **once per database** and sanity-check it:

```bash
docker exec -it rag-pg psql -U rag -d rag -c "CREATE EXTENSION IF NOT EXISTS vector;"
docker exec -it rag-pg psql -U rag -d rag -c "SELECT '[1,2,3]'::vector;"
```

The connection string you'll use from Python:
`postgresql://rag:rag@localhost:5432/rag`.

---

## 2. Theory

### 2.1 The `VectorStore` Protocol pays off (again)

Back in Step 04 you defined:

```python
class VectorStore(Protocol):
    def add(self, chunk: EmbeddedChunk) -> None: ...
    def search(self, query: Embedding, k: int) -> list[RetrievedChunk]: ...
```

`PgVectorStore` only has to satisfy *that* — same two methods, same return type.
Anywhere a `VectorStore` is expected (the demo, a future retrieval service), the
Postgres-backed store drops straight in. This is the **same structural-typing
lesson** as the `Embedder`, one layer down: the interface is the contract, the
backing store is an implementation detail.

### 2.2 What pgvector actually adds

A `vector(N)` column stores an `N`-dimensional array of floats — `N` is **fixed
by your embedding model** (e.g. 768 for `nomic-embed-text`, the same number you
met in Step 05). pgvector adds three distance operators:

| Operator | Meaning | Use when |
|---|---|---|
| `<->` | Euclidean (L2) distance | vectors not normalized |
| `<#>` | negative inner product | vectors normalized, want speed |
| `<=>` | **cosine distance** | you want cosine similarity |

We want `<=>`. **But read the next section carefully — it returns _distance_, not
_similarity_, and that flips your ranking.**

### 2.3 The gotcha: cosine *distance* vs cosine *similarity*

Your `InMemoryVectorStore` ranks by cosine **similarity** — *higher is better*,
`1.0` is identical. pgvector's `<=>` returns cosine **distance**:

```
cosine_distance = 1 - cosine_similarity
```

So *lower* is better, `0.0` is identical. Two consequences you must get right:

1. **Ordering:** nearest neighbours are `ORDER BY embedding <=> query ASC`
   (ascending — smallest distance first). Not `DESC`.
2. **Score:** your `RetrievedChunk.score` field means *similarity* (higher =
   better) everywhere else in the codebase. To keep that contract, convert:
   `score = 1 - distance`. If you store the raw distance as `score`, your store
   silently disagrees with `InMemoryVectorStore` about what "best" means.

This is the single most important correctness point in this step. A test that
asserts the same ranking as the in-memory store will catch it.

### 2.4 Similarity moves out of Python

In the in-memory store, *you* looped over every chunk and called
`cosine_similarity`. Now the **database** does that — in one SQL statement:

```sql
SELECT source, position, content, start_offset, end_offset,
       embedding_model, embedding,
       embedding <=> %(query)s AS distance
FROM chunks
ORDER BY embedding <=> %(query)s
LIMIT %(k)s;
```

Your `search` becomes: send this query, map each row back into an
`EmbeddedChunk` + `RetrievedChunk`. The math left Python entirely. (Later, an
index — `ivfflat` or `hnsw` — makes this sublinear; ignore that for now,
correctness first.)

### 2.5 Connections are a resource — inject them

Same lesson as injecting `httpx.Client` in Step 05. A DB connection is a scarce,
stateful resource (a socket, a transaction). If `PgVectorStore` opens its own
hidden connection, tests can't control it and you leak sockets. Accept a
connection (or a connection factory) so the caller owns its lifecycle:

```python
def __init__(self, connection: psycopg.Connection) -> None:
    self._conn = connection
```

We'll use **psycopg 3** (`import psycopg`) — the modern driver. It uses
`%(name)s` **parameterized** queries: never f-string SQL together (that's SQL
injection, and it's also just fragile). Let the driver quote for you.

### 2.6 Serializing an `Embedding`

Your `Embedding` is a `tuple[float, ...]`. The `pgvector` Python package
registers an adapter so psycopg can send a list/tuple straight into a `vector`
column and read one back:

```python
from pgvector.psycopg import register_vector
register_vector(connection)   # once, after connecting
```

After that, `%(embedding)s` accepts your tuple and rows come back as vectors you
can `tuple(...)`.

---

## 3. The task

Add two runtime dependencies (`uv add psycopg[binary] pgvector`), then create
`src/rag_prototype/pgvector_store.py`:

1. A `PgVectorStore` class satisfying the `VectorStore` Protocol
   (`add`, `search`) — mypy must confirm it's assignable to `VectorStore`.
2. A constructor taking an injected `psycopg.Connection` (register the vector
   adapter on it).
3. A schema helper (e.g. `create_schema(conn)`) that runs the `CREATE EXTENSION`
   + `CREATE TABLE` DDL. Keep it raw SQL — **no ORM, no Alembic yet**; the point
   is to see the mechanics before a framework hides them.
4. `add(chunk)` inserts one `EmbeddedChunk` (all its fields + the vector).
5. `search(query, k)` runs the cosine-distance query, converts each row back into
   a `RetrievedChunk`, and returns them ranked best-first — **with `score` as
   similarity (`1 - distance`)**, matching `InMemoryVectorStore`.

### Schema sketch (decide the details yourself)

```sql
CREATE TABLE IF NOT EXISTS chunks (
    id            BIGSERIAL PRIMARY KEY,
    source        TEXT    NOT NULL,
    position      INTEGER NOT NULL,
    content       TEXT    NOT NULL,
    start_offset  INTEGER NOT NULL,
    end_offset    INTEGER NOT NULL,
    embedding_model TEXT  NOT NULL,
    embedding     VECTOR(768) NOT NULL
);
```

Decide: is `VECTOR(768)` hard-coded, or is the dimension a constructor argument?
(Think back to "you cannot mix vectors from two different embedders in one
store.")

## 4. Acceptance criteria

- `PgVectorStore` structurally satisfies `VectorStore` (assignable to a
  `VectorStore`-typed variable; mypy confirms).
- `add` then `search` round-trips: a chunk you insert comes back with **every
  field intact** (source, position, content, offsets, model, embedding).
- `search(query, k)` returns at most `k`, ranked **best-first**, with `score`
  meaning cosine *similarity* — an exact-match query scores ~`1.0`, not `0.0`.
- The ranking **agrees with `InMemoryVectorStore`** for the same data (a great
  cross-check test: index the same chunks in both, assert identical order).
- Non-positive `k` → `ValueError` (same contract as the in-memory store).
- SQL is parameterized (`%(name)s`), never string-formatted.
- Fully typed; `ruff`, `mypy` green.

## 5. Testing — the honest tradeoff

Step 05 was mockable: `httpx.MockTransport` let us fake the boundary because we
only cared about *the request we send and the response we parse*. **A SQL store
is different** — the thing under test *is* the SQL and how pgvector ranks. A fake
that returns canned rows would test nothing real.

So this step's tests are **integration tests against a real pgvector Postgres**:

- Mark them `@pytest.mark.integration` (register the marker in `pyproject.toml`:
  `[tool.pytest.ini_options] markers = ["integration: needs external services"]`).
- **Skip** when no database is reachable (catch `psycopg.OperationalError`) so
  the default `pytest` run stays green with nothing running.
- Use a **fixture** that connects, creates the schema in a throwaway
  transaction, yields the store, and **rolls back** (or `TRUNCATE`s) so tests
  don't pollute each other. Transaction-per-test is the clean pattern.

## 6. Hints, not solutions

- `register_vector(conn)` **after** connecting, **before** any vector query.
- `conn.execute("...", {"query": query_vector, "k": k})` — psycopg 3 takes a dict
  for `%(name)s` params. `.fetchall()` gives you rows.
- Map a row to `EmbeddedChunk` by rebuilding the `TextChunk` first (its
  `__post_init__` invariants will validate your round-trip for free — a nice
  safety net).
- For the cross-check test, reuse `make_embedded_chunk` and the `HashingEmbedder`
  from `tests/test_store.py`; feed the same chunks to both stores.
- Keep DDL in a function you call from the test fixture, not at import time.
