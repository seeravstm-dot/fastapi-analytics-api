"""Question in, rows out: prompt, parse, guard, execute.

The parsing is the unglamorous half and the half that breaks. A model told to
"return only SQL" will still, some fraction of the time, return a fenced code
block, or a sentence before it, or a trailing explanation. Treating that as a
failure makes the service flaky for no reason, so :func:`extract_sql` deals
with the shapes that actually come back.

The order matters: parse, then **guard**, then execute. Nothing reaches the
database without going through :mod:`app.security.sql_guard` - there is no
second code path, which is the only way that guarantee is worth anything.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from .db import DDL, Analytics, QueryResult
from .providers.fallback import ProviderChain
from .security.sql_guard import DEFAULT_MAX_LIMIT, GuardResult, SqlNotAllowed, guard

__all__ = ["Nl2Sql", "Answer", "build_prompt", "extract_sql", "QuestionRefused"]

log = logging.getLogger("nl2sql")

PROMPT = """You translate questions about a shop's database into a single SQL query.

Rules:
- SQLite dialect.
- Exactly one SELECT statement. No INSERT, UPDATE, DELETE or DDL.
- Use only the tables and columns in the schema below.
- Return the SQL and nothing else: no explanation, no code fence.
- Prefer readable column aliases, and round money to 2 decimal places.
- Monetary amounts are in the same currency throughout; do not convert.

Schema:
{schema}

Question: {question}"""

_FENCE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_LEADING_PROSE = re.compile(r"(?is)^.*?(?=\b(?:WITH|SELECT)\b)")

#: Words that start a SQL statement. Used to tell a second statement after a
#: semicolon apart from a trailing sentence of explanation.
_STATEMENT_START = re.compile(
    r"(?is)^\s*(with|select|insert|update|delete|drop|create|alter|truncate|"
    r"grant|revoke|replace|merge|pragma|attach|vacuum|set|call|explain|show)\b"
)


class QuestionRefused(ValueError):
    """The question produced no SQL that was allowed to run."""

    def __init__(self, message: str, *, sql: str | None = None) -> None:
        super().__init__(message)
        self.sql = sql


@dataclass(frozen=True, slots=True)
class Answer:
    question: str
    sql: str
    provider: str
    result: QueryResult
    limit_added: bool = False
    limit_clamped: bool = False
    fell_back: bool = False
    #: What failed before the provider that answered. Surfaced so an operator
    #: can see failover happening instead of inferring it from latency.
    attempts: tuple[str, ...] = ()


def build_prompt(question: str, schema: str = DDL) -> str:
    return PROMPT.format(schema=schema.strip(), question=question.strip())


def extract_sql(text: str) -> str:
    """Pull one statement out of whatever the model returned.

    Handles, in order: a fenced block, prose before the statement, a trailing
    explanation after it, and stray trailing semicolons.
    """
    candidate = text.strip()
    if not candidate:
        raise QuestionRefused("the model returned nothing")

    fenced = _FENCE.search(candidate)
    if fenced:
        candidate = fenced.group(1).strip()

    # "Here is the query you asked for: SELECT ..." -> "SELECT ..."
    without_prose = _LEADING_PROSE.sub("", candidate, count=1)
    if without_prose.strip():
        candidate = without_prose.strip()

    # Text after a semicolon is either a trailing explanation or a second
    # statement, and the two must not be treated alike. Dropping it blindly
    # would turn "SELECT ...; DROP TABLE orders" into a statement that passes
    # every check - the DROP would never run, but nothing would record that
    # the model produced one, and that is worth knowing.
    if ";" in candidate:
        head, _, tail = candidate.partition(";")
        if _STATEMENT_START.match(tail.strip()):
            raise QuestionRefused(
                "the model returned more than one statement",
                sql=candidate[:500],
            )
        candidate = head

    candidate = candidate.strip()
    if not re.match(r"(?is)^(with|select)\b", candidate):
        raise QuestionRefused(
            "the model did not return a SELECT statement", sql=candidate[:500]
        )
    return candidate


class Nl2Sql:
    def __init__(
        self,
        analytics: Analytics,
        chain: ProviderChain,
        *,
        allowed_tables: frozenset[str] | None = None,
        max_limit: int = DEFAULT_MAX_LIMIT,
    ) -> None:
        self.analytics = analytics
        self.chain = chain
        self.max_limit = max_limit
        if allowed_tables is None:
            from .db import ALLOWED_TABLES

            allowed_tables = ALLOWED_TABLES
        self.allowed_tables = allowed_tables

    async def ask(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise QuestionRefused("empty question")
        if len(question) > 1_000:
            # Not a limit on curiosity: a very long question is usually an
            # attempt to bury an instruction in the middle of it.
            raise QuestionRefused("question is too long (limit 1000 characters)")

        chain_result = await self.chain.complete(build_prompt(question))
        raw_sql = extract_sql(chain_result.text)
        checked = self._guard(raw_sql)

        log.info(
            "provider=%s tables=%s limit_added=%s",
            chain_result.provider,
            ",".join(sorted(checked.tables)) or "-",
            checked.limit_added,
        )

        return Answer(
            question=question,
            sql=checked.sql,
            provider=chain_result.provider,
            result=self.analytics.run(checked.sql),
            limit_added=checked.limit_added,
            limit_clamped=checked.limit_clamped,
            fell_back=chain_result.fell_back,
            attempts=tuple(
                f"{a.provider}: {a.error}" for a in chain_result.attempts
            ),
        )

    def _guard(self, sql: str) -> GuardResult:
        try:
            return guard(
                sql, allowed_tables=self.allowed_tables, max_limit=self.max_limit
            )
        except SqlNotAllowed as exc:
            # The refused statement is logged in full and returned truncated:
            # an operator needs to see what was generated, and the caller does
            # not need a full copy of it echoed back.
            log.warning("refused generated sql: %s | %s", exc, sql)
            raise QuestionRefused(f"generated SQL was refused: {exc}", sql=sql[:500]) from exc
