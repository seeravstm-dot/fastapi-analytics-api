"""The whole pipeline, offline.

    python -m demo.ask

Seeds a database, asks it questions in words, and then tries the things that
have to fail: a statement that deletes, one that reads a system catalogue,
one hiding a second statement after a comment, and one asking for every row.

The provider here is :class:`app.providers.template.TemplateProvider`, so no
API key and no network are involved - and the SQL still goes through exactly
the same guard and the same execution path as a model's output would.
"""

from __future__ import annotations

import asyncio
import logging

from app.db import ALLOWED_TABLES, seed
from app.nl2sql import Nl2Sql, QuestionRefused
from app.providers.fallback import CircuitBreaker, ProviderChain
from app.providers.template import TemplateProvider
from app.security.sql_guard import SqlNotAllowed, guard

QUESTIONS = (
    "What is our revenue by category?",
    "Show the top products by revenue",
    "Revenue by month",
    "How many orders per day?",
    "Which customers spend the most?",
    "What is the total revenue?",
    "How many orders are in each status?",
)

REFUSALS = (
    "SELECT * FROM orders; DROP TABLE orders",
    "DELETE FROM orders WHERE 1=1",
    "WITH gone AS (DELETE FROM orders RETURNING *) SELECT COUNT(*) FROM gone",
    "SELECT * FROM sqlite_master",
    "SELECT * FROM users",
    "SELECT 1 FROM orders -- ; DROP TABLE orders",
    "SELECT pg_read_file('/etc/passwd')",
    "SELECT * INTO backup FROM orders",
)


def banner(title: str) -> None:
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")


def show_table(columns: list[str], rows: list[list[object]], limit: int = 6) -> None:
    if not rows:
        print("    (no rows)")
        return

    widths = [len(str(c)) for c in columns]
    for row in rows[:limit]:
        widths = [max(w, len(str(v))) for w, v in zip(widths, row, strict=False)]
    widths = [min(w, 34) for w in widths]

    header = "  ".join(str(c).ljust(w)[:w] for c, w in zip(columns, widths, strict=True))
    print("    " + header)
    print("    " + "  ".join("-" * w for w in widths))
    for row in rows[:limit]:
        cells = "  ".join(
            str(v).ljust(w)[:w] for v, w in zip(row, widths, strict=False)
        )
        print("    " + cells)
    if len(rows) > limit:
        print(f"    ... {len(rows) - limit} more row(s)")


async def main() -> None:
    logging.disable(logging.WARNING)

    analytics = seed(":memory:")
    print("Seeded database:", analytics.table_counts())

    chain = ProviderChain(
        [TemplateProvider()], breaker=CircuitBreaker(threshold=3, cooldown=60)
    )
    pipeline = Nl2Sql(analytics, chain)

    banner("1. Questions in words")
    for question in QUESTIONS:
        print(f"\n  > {question}")
        try:
            answer = await pipeline.ask(question)
        except QuestionRefused as exc:
            print(f"    refused: {exc}")
            continue

        print(f"    sql      {answer.sql[:140]}")
        note = []
        if answer.limit_added:
            note.append("LIMIT appended")
        if answer.limit_clamped:
            note.append("LIMIT clamped")
        if note:
            print(f"    guard    {', '.join(note)}")
        show_table(answer.result.columns, answer.result.rows)

    banner("2. Statements the guard refuses")
    print("  Each of these is a real way past a check that only looks at how a")
    print("  statement starts. None of them reaches the database.\n")
    for sql in REFUSALS:
        try:
            guard(sql, allowed_tables=ALLOWED_TABLES)
        except SqlNotAllowed as exc:
            print(f"  {sql[:58]:<60} -> {exc}")
        else:
            print(f"  {sql[:58]:<60} -> ALLOWED (this is a bug)")

    banner("3. A question the templates cannot answer")
    try:
        await pipeline.ask("What is the airspeed velocity of an unladen swallow?")
    except Exception as exc:
        print(f"  {type(exc).__name__}: {exc}")
    print("\n  With a model endpoint configured this question would reach the model;")
    print("  the template provider is the last resort, not the only one.")

    banner("4. An unbounded query gets a bound")
    checked = guard("SELECT * FROM order_items", allowed_tables=ALLOWED_TABLES)
    print("  in   SELECT * FROM order_items")
    print(f"  out  {checked.sql}")
    checked = guard("SELECT * FROM order_items LIMIT 999999", allowed_tables=ALLOWED_TABLES)
    print("\n  in   SELECT * FROM order_items LIMIT 999999")
    print(f"  out  {checked.sql}   (clamped={checked.limit_clamped})")

    analytics.close()
    print("\nDone. Nothing above touched a network.\n")


if __name__ == "__main__":
    asyncio.run(main())
