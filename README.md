# fastapi-analytics-api

[![tests](https://github.com/seeravstm-dot/fastapi-analytics-api/actions/workflows/ci.yml/badge.svg)](https://github.com/seeravstm-dot/fastapi-analytics-api/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![tests count](https://img.shields.io/badge/tests-169-brightgreen)

Ask a question in words, get rows back. A FastAPI service that turns natural
language into SQL, checks the SQL before running it, and keeps answering when
the model provider is down.

The translation is the easy part. The two things that decide whether this can
face a real database are **what happens when the generated SQL is dangerous**
and **what happens when no provider answers** — so those are what the code is
organised around.

## Run it

```bash
docker compose up
```

Seeds a shop database, asks it questions, then tries the statements that have
to fail. No API key, no network.

```
Seeded database: {'categories': 5, 'customers': 120, 'order_items': 2258,
                  'orders': 900, 'products': 20}

  > What is our revenue by category?
    category   revenue
    ---------  --------
    Bakery     31821.76
    Tea        26065.59
    Coffee     24572.98

2. Statements the guard refuses
  SELECT * FROM orders; DROP TABLE orders      -> only one statement is allowed, got 2
  WITH gone AS (DELETE FROM orders ...)        -> DELETE is not allowed
  SELECT * FROM sqlite_master                  -> sqlite_master is a system object
  SELECT * FROM users                          -> table 'users' is not in the allowlist
  SELECT 1 FROM orders -- ; DROP TABLE orders  -> comments are not allowed
  SELECT pg_read_file('/etc/passwd')           -> function pg_read_file() is not allowed
  SELECT * INTO backup FROM orders             -> INTO is not allowed
```

To serve the API: `docker compose --profile api up`, then

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question":"revenue by category"}'
```

## The part worth reading

**[`app/security/sql_guard.py`](app/security/sql_guard.py) — deciding whether
generated SQL may run.** The README is explicit about this being the *second*
line of defence: the first is a connection that physically cannot write
(`PRAGMA query_only` here, a `SELECT`-only role on PostgreSQL). A guard
without that role is one parser quirk away from being the only thing between a
generated string and the data.

What it adds on top of the role — because a read-only account can still be
made to read the wrong thing, or to return a million rows:

| statement | why it is refused |
|---|---|
| `SELECT 1; DROP TABLE orders` | two statements |
| `SELECT 1 FROM orders -- ; DROP TABLE orders` | comments are refused, not stripped |
| `WITH x AS (DELETE FROM orders RETURNING *) SELECT * FROM x` | write keywords are checked everywhere, including inside a CTE — this is valid PostgreSQL and a real way past a check that only reads the first word |
| `SELECT * FROM information_schema.tables` | system catalogue |
| `SELECT * FROM auth_tokens` | not on the allowlist |
| `SELECT pg_read_file('/etc/passwd')` | filesystem function |
| `SELECT * FROM orders` | allowed, with `LIMIT 1000` appended |

It is also deliberate about what it does **not** ban. `REPLACE()` is an
ordinary string function and `comment` is an ordinary column name, so banning
those words would cost real queries for nothing; the dangerous statements that
use them are caught by other rules.

**[`app/providers/fallback.py`](app/providers/fallback.py) — staying up when a
provider is not.** Three decisions around a ten-line loop:

- A timeout is retried; a rejected API key is not. Retrying a permanent
  failure spends the request's time budget to reach the answer it already had.
- A circuit breaker, so a provider that has been down for an hour stops
  costing a full timeout on every request.
- **The breaker cannot deadlock the service.** If every breaker is open, every
  provider is tried anyway. A breaker whose worst case is "the service answers
  nothing at all" is worse than the failure it was added to contain.

Last in the chain is [`template.py`](app/providers/template.py): keyword-matched
SQL that never leaves the process. During a provider outage a dashboard shows
yesterday's top products instead of an error.

**[`app/nl2sql.py`](app/nl2sql.py) — parsing what the model actually returns.**
Told to return only SQL, a model still returns a fenced block, or a sentence
first, or an explanation after. Treating those as failures makes the service
flaky for no reason. But text after a semicolon is handled by looking at it:
a trailing sentence is dropped, a second *statement* is refused — truncating
`SELECT ...; DROP TABLE orders` into a clean query would be safe and would
also hide the fact that the model produced a DROP.

## Tests

```bash
python -m pytest        # 169 tests in ~5s, no network, no API key
```

- [`test_sql_guard.py`](tests/test_sql_guard.py) — 70 statements: the ordinary
  analytics that must pass and the injections that must not
- [`test_fallback.py`](tests/test_fallback.py) — retry rules, breaker opening
  and closing, a hanging provider being cut off; nothing sleeps, the clock is
  injected
- [`test_nl2sql.py`](tests/test_nl2sql.py) — output parsing, and that every
  path to the database goes through the guard
- [`test_db_and_charts.py`](tests/test_db_and_charts.py) — the seed is
  reproducible, order totals agree with their line items, and a result that
  cannot be charted says so instead of drawing something untrue

## API

| route | |
|---|---|
| `POST /query` | `{"question": "..."}` → SQL, columns, rows, which provider answered |
| `POST /query.png` | the same question as a bar chart, with the SQL in a header |
| `GET /schema` | the DDL the model is given, plus row counts |
| `GET /health` | status and the provider chain in order |

Status codes are meant to be acted on without reading the body: **422** the
question could not become runnable SQL (rephrase), **503** no provider is
reachable (retry, and `Retry-After` says when), **500** a bug.

## Layout

```
app/security/sql_guard.py      what may run, and why not
app/providers/fallback.py      ordered failover, retries, circuit breaker
app/providers/template.py      keyword-matched SQL, the last resort
app/providers/openai_compatible.py  any /chat/completions endpoint
app/nl2sql.py                  prompt, parse, guard, execute - in that order
app/db.py                      schema, a deterministic seed, read-only access
app/charts.py                  a bar chart, or an honest refusal
app/api.py                     routes and status codes
demo/ask.py                    the whole pipeline, offline
```

## Notes

- **The DDL is the prompt.** `app/db.py:DDL` is handed to the model verbatim,
  so what the model is told about the schema cannot drift from what exists —
  the usual cause of generated SQL referencing a column renamed last spring.
- **Temperature 0.** The same question should produce the same SQL; a query
  that changes shape between identical requests cannot be cached and is
  unpleasant to debug.
- **The seed is deterministic.** Same arguments, same bytes, so the figures
  above are reproducible. There is no Faker dependency — a fixed LCG is
  smaller and never changes its output between library versions. (Its low
  bits are barely random, which is why `below()` shifts first; `% 6` on the
  raw value gave three of the six order statuses and one surname for every
  customer.)
- **For PostgreSQL**, replace `app.db.Analytics` with a `psycopg` connection
  on a role created as `GRANT SELECT` and nothing else. The guard is unchanged
  and stays the second layer, not the first.
- Adding a provider endpoint is one line in `KNOWN_ENDPOINTS`.

MIT licensed.
