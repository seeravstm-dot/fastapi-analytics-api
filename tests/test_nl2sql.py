"""Prompt assembly, output parsing, and the guarantee that nothing skips the guard.

The parsing tests are the ones that earn their keep. A model told to return
only SQL still returns a fenced block, or a sentence first, or an explanation
afterwards, some fraction of the time. Treating any of those as a failure
makes the service flaky for no reason.
"""

from __future__ import annotations

import pytest

from app.db import ALLOWED_TABLES, seed
from app.nl2sql import Nl2Sql, QuestionRefused, build_prompt, extract_sql
from app.providers.base import Completion
from app.providers.fallback import ProviderChain


class Canned:
    """Returns whatever text the test gives it."""

    name = "canned"

    def __init__(self, text: str) -> None:
        self.text = text
        self.prompts: list[str] = []

    async def complete(self, prompt: str, *, timeout: float = 0.0) -> Completion:
        self.prompts.append(prompt)
        return Completion(text=self.text, provider=self.name)


@pytest.fixture
def analytics():
    with seed(":memory:", customers=10, orders=30) as database:
        yield database


def pipeline_with(text: str, analytics) -> tuple[Nl2Sql, Canned]:
    provider = Canned(text)
    return Nl2Sql(analytics, ProviderChain([provider])), provider


# ---------------------------------------------------------------- the prompt


def test_the_prompt_carries_the_real_schema() -> None:
    prompt = build_prompt("revenue by category")

    assert "CREATE TABLE IF NOT EXISTS orders" in prompt
    assert "revenue by category" in prompt


def test_the_prompt_states_the_dialect_and_the_single_statement_rule() -> None:
    prompt = build_prompt("anything")

    assert "SQLite" in prompt
    assert "one SELECT statement" in prompt


def test_the_question_is_last() -> None:
    """So a question cannot be mistaken for part of the schema."""
    prompt = build_prompt("how many orders")

    assert prompt.rstrip().endswith("how many orders")


# ---------------------------------------------------------------- the parsing


def test_a_bare_statement_is_returned_as_is() -> None:
    assert extract_sql("SELECT 1 FROM orders") == "SELECT 1 FROM orders"


def test_whitespace_is_trimmed() -> None:
    assert extract_sql("\n\n  SELECT 1 FROM orders  \n") == "SELECT 1 FROM orders"


@pytest.mark.parametrize(
    "text",
    [
        "```sql\nSELECT 1 FROM orders\n```",
        "```SQL\nSELECT 1 FROM orders\n```",
        "```\nSELECT 1 FROM orders\n```",
        "Here you go:\n```sql\nSELECT 1 FROM orders\n```\nHope that helps.",
    ],
)
def test_a_fenced_block_is_unwrapped(text: str) -> None:
    assert extract_sql(text) == "SELECT 1 FROM orders"


def test_leading_prose_is_dropped() -> None:
    text = "Sure! Here is the query you asked for: SELECT id FROM orders"

    assert extract_sql(text) == "SELECT id FROM orders"


def test_a_trailing_explanation_is_dropped() -> None:
    text = "SELECT id FROM orders; This counts every order in the table."

    assert extract_sql(text) == "SELECT id FROM orders"


def test_a_second_statement_is_refused_not_quietly_dropped() -> None:
    """Truncating at the semicolon would make this look like a clean query.
    The DROP would never run, but nothing would record that it was produced."""
    with pytest.raises(QuestionRefused, match="more than one statement"):
        extract_sql("SELECT * FROM orders; DROP TABLE orders")


def test_the_difference_is_whether_the_tail_is_sql() -> None:
    assert extract_sql("SELECT 1 FROM orders; nice, right?") == "SELECT 1 FROM orders"
    with pytest.raises(QuestionRefused):
        extract_sql("SELECT 1 FROM orders; SELECT 2 FROM orders")


def test_a_cte_is_recognised_as_a_statement() -> None:
    text = "WITH recent AS (SELECT * FROM orders) SELECT COUNT(*) FROM recent"

    assert extract_sql(text).startswith("WITH")


def test_empty_output_is_refused() -> None:
    with pytest.raises(QuestionRefused, match="returned nothing"):
        extract_sql("   ")


def test_prose_without_any_statement_is_refused() -> None:
    with pytest.raises(QuestionRefused, match="did not return a SELECT"):
        extract_sql("I am sorry, I cannot answer questions about your database.")


def test_the_refused_output_is_attached_to_the_error() -> None:
    """So an operator can see what the model actually said."""
    with pytest.raises(QuestionRefused) as excinfo:
        extract_sql("DELETE FROM orders")

    assert excinfo.value.sql == "DELETE FROM orders"


# ------------------------------------------------------------ the whole path


async def test_a_question_becomes_rows(analytics) -> None:
    pipeline, _ = pipeline_with(
        "SELECT status, COUNT(*) AS n FROM orders GROUP BY status", analytics
    )

    answer = await pipeline.ask("orders by status")

    assert answer.result.row_count > 0
    assert answer.result.columns == ["status", "n"]
    assert answer.provider == "canned"


async def test_a_limit_is_added_on_the_way_through(analytics) -> None:
    pipeline, _ = pipeline_with("SELECT * FROM orders", analytics)

    answer = await pipeline.ask("everything")

    assert answer.limit_added is True
    assert answer.sql.endswith("LIMIT 1000")


async def test_a_fenced_answer_still_executes(analytics) -> None:
    pipeline, _ = pipeline_with("```sql\nSELECT COUNT(*) AS n FROM orders\n```", analytics)

    answer = await pipeline.ask("how many orders")

    assert answer.result.rows[0][0] == 30


@pytest.mark.parametrize(
    "generated",
    [
        "DELETE FROM orders",
        "SELECT * FROM orders; DROP TABLE orders",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM auth_tokens",
        "WITH x AS (DELETE FROM orders RETURNING *) SELECT * FROM x",
        "SELECT pg_read_file('/etc/passwd')",
    ],
)
async def test_dangerous_generated_sql_never_runs(analytics, generated: str) -> None:
    """There is one code path to the database, and it goes through the guard."""
    pipeline, _ = pipeline_with(generated, analytics)

    with pytest.raises(QuestionRefused):
        await pipeline.ask("something")


async def test_the_refusal_says_which_rule_fired(analytics) -> None:
    pipeline, _ = pipeline_with("SELECT * FROM auth_tokens", analytics)

    with pytest.raises(QuestionRefused) as excinfo:
        await pipeline.ask("tokens please")

    assert "allowlist" in str(excinfo.value)
    assert excinfo.value.sql == "SELECT * FROM auth_tokens"


async def test_the_data_is_untouched_after_a_refusal(analytics) -> None:
    before = analytics.table_counts()
    pipeline, _ = pipeline_with("DELETE FROM orders", analytics)

    with pytest.raises(QuestionRefused):
        await pipeline.ask("delete everything")

    assert analytics.table_counts() == before


async def test_the_connection_itself_refuses_writes(analytics) -> None:
    """The first line of defence, independent of the guard: even a statement
    that got through could not change anything."""
    import sqlite3

    with pytest.raises(sqlite3.OperationalError):
        analytics.conn.execute("DELETE FROM orders")


async def test_an_empty_question_is_refused(analytics) -> None:
    pipeline, provider = pipeline_with("SELECT 1", analytics)

    with pytest.raises(QuestionRefused, match="empty question"):
        await pipeline.ask("   ")

    assert provider.prompts == []  # no provider call, no cost


async def test_an_overlong_question_is_refused(analytics) -> None:
    """Not a limit on curiosity: a very long question is usually an attempt to
    bury an instruction in the middle of it."""
    pipeline, provider = pipeline_with("SELECT 1", analytics)

    with pytest.raises(QuestionRefused, match="too long"):
        await pipeline.ask("why " * 400)

    assert provider.prompts == []


async def test_the_allowlist_can_be_narrowed(analytics) -> None:
    """A tenant that may only see orders should only see orders."""
    provider = Canned("SELECT * FROM products")
    pipeline = Nl2Sql(
        analytics, ProviderChain([provider]), allowed_tables=frozenset({"orders"})
    )

    with pytest.raises(QuestionRefused, match="allowlist"):
        await pipeline.ask("products")


async def test_the_default_allowlist_is_the_schema(analytics) -> None:
    pipeline, _ = pipeline_with("SELECT 1", analytics)

    assert pipeline.allowed_tables == ALLOWED_TABLES


async def test_failover_is_reported_on_the_answer(analytics) -> None:
    """So an operator sees failover happening rather than inferring it from
    latency."""
    from app.providers.base import ProviderError

    class Down:
        name = "down"

        async def complete(self, prompt: str, *, timeout: float = 0.0):
            raise ProviderError("HTTP 503", transient=False)

    pipeline = Nl2Sql(
        analytics,
        ProviderChain([Down(), Canned("SELECT 1 AS one")], attempts_per_provider=1),
    )

    answer = await pipeline.ask("anything")

    assert answer.fell_back is True
    assert answer.provider == "canned"
    assert answer.attempts == ("down: HTTP 503",)
