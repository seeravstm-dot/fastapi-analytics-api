"""Decide whether a generated SQL statement may run.

**This is a second line of defence, not the first one.** The first is a
database role that cannot write: ``GRANT SELECT`` on the analytics views and
nothing else. If that role is in place, a statement that slips past this guard
still cannot delete anything. A guard without the role is one parser quirk
away from being the only thing between a generated string and the data, and
parsers have quirks.

What it adds on top of the role: a read-only account can still be made to
read the wrong thing (another tenant's table, a system catalogue, a file on
disk through ``pg_read_file``) or to return a million rows and exhaust the
process. Those are what the checks below are for.

Checks, in the order they run and roughly in order of how often they fire:

1. **One statement only.** ``SELECT 1; DROP TABLE orders`` is two.
2. **No comments.** They are the classic way to hide the second half of a
   statement from a naive check, and an analytical query has no use for them.
3. **SELECT, or WITH ending in SELECT.** Nothing else.
4. **No write or administrative keyword anywhere**, including inside a CTE.
   ``WITH x AS (DELETE FROM orders RETURNING *) SELECT * FROM x`` is a real
   PostgreSQL statement and a real way past a check that only looks at how the
   statement starts.
5. **Only allowlisted tables**, plus any CTE the statement defines itself. No
   system catalogues.
6. **No filesystem or network functions.**
7. **A LIMIT, always.** Appended when missing, clamped when too large.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import sqlparse
from sqlparse import tokens as T
from sqlparse.sql import Statement

__all__ = ["guard", "GuardResult", "SqlNotAllowed", "DEFAULT_MAX_LIMIT"]

DEFAULT_MAX_LIMIT = 1_000

#: Anything that writes, changes structure, changes permissions, or reaches
#: outside the current session. Matched on keyword tokens, so a column named
#: "update_time" is unaffected.
FORBIDDEN_KEYWORDS: frozenset[str] = frozenset(
    {
        # REPLACE and COMMENT are deliberately absent: REPLACE() is an
        # ordinary string function and "comment" is an ordinary column name,
        # so banning the words costs real queries. The statements that use
        # them destructively - REPLACE INTO, COMMENT ON - are caught by INTO
        # and by the SELECT-only rule.
        "INSERT", "UPDATE", "DELETE", "MERGE", "UPSERT",
        "DROP", "CREATE", "ALTER", "TRUNCATE", "RENAME",
        "GRANT", "REVOKE", "SET", "RESET", "ALTER SYSTEM",
        "ATTACH", "DETACH", "PRAGMA", "VACUUM", "ANALYZE", "REINDEX",
        "COPY", "LOAD", "IMPORT", "EXPORT", "OUTFILE", "DUMPFILE", "INTO",
        "CALL", "DO", "EXECUTE", "PREPARE", "DEALLOCATE",
        "BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT", "START", "LOCK",
        "NOTIFY", "LISTEN", "UNLISTEN", "DISCARD", "CLUSTER", "REFRESH",
    }
)

#: Functions that read files, run shell commands or open connections.
FORBIDDEN_FUNCTIONS: frozenset[str] = frozenset(
    {
        "pg_read_file", "pg_read_binary_file", "pg_ls_dir", "pg_stat_file",
        "lo_import", "lo_export", "dblink", "dblink_exec",
        "pg_sleep", "pg_terminate_backend", "pg_cancel_backend",
        "readfile", "writefile", "load_extension", "edit", "fts3_tokenizer",
        "load_file", "benchmark", "sleep", "sys_exec", "sys_eval",
        "xp_cmdshell", "openrowset", "opendatasource",
    }
)

#: Catalogues that describe the database rather than hold business data. A
#: read-only role can read these, and they are where an attacker looks first.
SYSTEM_OBJECTS: frozenset[str] = frozenset(
    {
        "sqlite_master", "sqlite_temp_master", "sqlite_schema", "sqlite_sequence",
        "information_schema", "pg_catalog", "pg_class", "pg_tables", "pg_user",
        "pg_shadow", "pg_authid", "pg_roles", "pg_settings", "pg_stat_activity",
        "mysql", "performance_schema", "sys",
    }
)

_JOIN_OR_FROM = re.compile(
    r"^(FROM|JOIN|INNER JOIN|LEFT JOIN|LEFT OUTER JOIN|RIGHT JOIN|"
    r"RIGHT OUTER JOIN|FULL JOIN|FULL OUTER JOIN|CROSS JOIN|STRAIGHT_JOIN)$"
)


class SqlNotAllowed(ValueError):
    """The statement was refused, with the reason in the message."""


@dataclass(frozen=True, slots=True)
class GuardResult:
    #: The statement to execute. Identical to the input unless a LIMIT was
    #: added or clamped.
    sql: str
    tables: frozenset[str]
    limit_added: bool = False
    limit_clamped: bool = False


def guard(
    sql: str,
    *,
    allowed_tables: frozenset[str] | set[str],
    max_limit: int = DEFAULT_MAX_LIMIT,
) -> GuardResult:
    """Validate and normalise a statement, or raise :class:`SqlNotAllowed`."""
    raw = sql.strip().rstrip(";").strip()
    if not raw:
        raise SqlNotAllowed("empty statement")

    statement = _single_statement(raw)
    _reject_comments(statement)
    _reject_forbidden_keywords(statement)
    _require_select(statement)

    cte_names = _cte_names(statement)
    allowed = {name.lower() for name in allowed_tables} | cte_names
    tables = _referenced_tables(statement)
    _check_tables(tables, allowed)
    _reject_forbidden_functions(statement)

    final, added, clamped = _apply_limit(raw, statement, max_limit)
    return GuardResult(
        sql=final,
        tables=frozenset(tables),
        limit_added=added,
        limit_clamped=clamped,
    )


# ----------------------------------------------------------------- the checks


def _single_statement(raw: str) -> Statement:
    parsed = [s for s in sqlparse.parse(raw) if str(s).strip().strip(";")]
    if not parsed:
        raise SqlNotAllowed("empty statement")
    if len(parsed) > 1:
        raise SqlNotAllowed(
            f"only one statement is allowed, got {len(parsed)} "
            "(a semicolon in the middle is how a second one gets in)"
        )
    return parsed[0]


def _reject_comments(statement: Statement) -> None:
    """Comments are refused rather than stripped.

    Stripping invites an argument about whether the parser removed exactly
    what a database would have ignored. Refusing has no such argument, and a
    generated analytical query has no reason to carry comments.
    """
    for token in statement.flatten():
        if token.ttype in T.Comment:
            raise SqlNotAllowed("comments are not allowed")


def _reject_forbidden_keywords(statement: Statement) -> None:
    """Reject write and administrative keywords anywhere in the statement.

    Anywhere, not just at the start: a CTE is a statement inside a statement,
    and PostgreSQL will happily run a DELETE in one.
    """
    # The leading word decides what the statement is, whatever the tokeniser
    # decided to call it - some dialect-specific words (PRAGMA, GRANT) are not
    # tagged as keywords. They would be refused anyway by the SELECT-only
    # rule, but "PRAGMA is not allowed" tells an operator more than "an
    # unrecognised statement".
    leading = next(
        (t for t in statement.flatten() if not t.is_whitespace and t.ttype not in T.Comment),
        None,
    )
    if leading is not None and leading.value.upper() in FORBIDDEN_KEYWORDS:
        raise SqlNotAllowed(f"{leading.value.upper()} is not allowed")

    for token in statement.flatten():
        if token.ttype in (T.Keyword, T.Keyword.DDL, T.Keyword.DML, T.Keyword.CTE):
            word = token.normalized.upper()
            if word in FORBIDDEN_KEYWORDS:
                raise SqlNotAllowed(f"{word} is not allowed")


def _require_select(statement: Statement) -> None:
    kind = statement.get_type()
    if kind == "SELECT":
        return

    # sqlparse reports UNKNOWN for some CTEs depending on version, so decide
    # from the tokens instead of trusting get_type().
    keywords = [
        token.normalized.upper()
        for token in statement.flatten()
        if token.ttype in (T.Keyword, T.Keyword.DML, T.Keyword.CTE)
    ]
    if keywords and keywords[0] == "WITH" and "SELECT" in keywords:
        return

    described = kind if kind != "UNKNOWN" else "an unrecognised statement"
    raise SqlNotAllowed(f"only SELECT is allowed, got {described}")


def _cte_names(statement: Statement) -> set[str]:
    """Names a ``WITH`` clause defines, which are legitimate to select from.

    Looks for ``name AS (``, which is what a CTE definition always is.
    """
    names: set[str] = set()
    tokens = [t for t in statement.flatten() if not t.is_whitespace]

    for index, token in enumerate(tokens):
        if token.ttype is not T.Name:
            continue
        following = [t for t in tokens[index + 1 : index + 4]]
        words = [t.normalized.upper() for t in following]
        opens_paren = any(
            t.ttype is T.Punctuation and t.value == "(" for t in following
        )
        if words[:1] == ["AS"] and opens_paren:
            names.add(token.value.strip('"').lower())
    return names


def _referenced_tables(statement: Statement) -> set[str]:
    """Names appearing after FROM or JOIN.

    Deliberately simple: anything that looks like a table reference is
    collected and then checked against the allowlist. Over-collecting is safe
    here - an extra name just has to be on the allowlist - whereas missing one
    would let an unlisted table through.
    """
    tables: set[str] = set()
    tokens = [t for t in statement.flatten() if not t.is_whitespace]
    expecting = False

    for index, token in enumerate(tokens):
        if token.ttype in (T.Keyword, T.Keyword.DML) and _JOIN_OR_FROM.match(
            token.normalized.upper()
        ):
            expecting = True
            continue

        if not expecting:
            continue

        if token.ttype is T.Punctuation and token.value == "(":
            expecting = False  # a subquery, not a table name
            continue

        if token.ttype in (T.Name, T.String.Symbol):
            name = token.value.strip('"').strip("`").lower()
            # schema.table - keep both parts so a system schema is caught
            dotted = (
                index + 2 < len(tokens)
                and tokens[index + 1].ttype is T.Punctuation
                and tokens[index + 1].value == "."
            )
            if dotted:
                tables.add(name)
                tables.add(tokens[index + 2].value.strip('"').lower())
            else:
                tables.add(name)
            expecting = False
            continue

        if token.ttype in (T.Keyword, T.Keyword.DML):
            expecting = False

    return tables


def _check_tables(tables: set[str], allowed: set[str]) -> None:
    for name in sorted(tables):
        if name in SYSTEM_OBJECTS:
            raise SqlNotAllowed(f"{name} is a system object and is not readable")
        if name not in allowed:
            raise SqlNotAllowed(
                f"table {name!r} is not in the allowlist "
                f"(allowed: {', '.join(sorted(allowed)) or 'none'})"
            )


def _reject_forbidden_functions(statement: Statement) -> None:
    tokens = [t for t in statement.flatten() if not t.is_whitespace]

    for index, token in enumerate(tokens):
        if token.ttype not in (T.Name, T.Name.Builtin, T.Keyword):
            continue
        is_call = (
            index + 1 < len(tokens)
            and tokens[index + 1].ttype is T.Punctuation
            and tokens[index + 1].value == "("
        )
        if is_call and token.value.lower() in FORBIDDEN_FUNCTIONS:
            raise SqlNotAllowed(f"function {token.value.lower()}() is not allowed")


# ------------------------------------------------------------------- the limit


_TRAILING_LIMIT = re.compile(r"(?i)\blimit\s+(\d+)\s*$")
_TRAILING_LIMIT_OFFSET = re.compile(r"(?i)\blimit\s+(\d+)\s*(offset\s+\d+)\s*$")


def _apply_limit(raw: str, statement: Statement, max_limit: int) -> tuple[str, bool, bool]:
    """Make sure the statement cannot return an unbounded number of rows.

    A generated query asking for every row of a large table is not malicious,
    just expensive: it arrives as a timeout and a process holding a few
    hundred megabytes. Appending a LIMIT costs nothing and removes the whole
    class of problem.
    """
    match = _TRAILING_LIMIT_OFFSET.search(raw) or _TRAILING_LIMIT.search(raw)

    if match is None:
        # No plain integer LIMIT at the end. A LIMIT inside a subquery is
        # perfectly normal and bounds nothing about the outer result, so the
        # outer statement gets its own.
        if _has_top_level_limit(statement):
            # A top-level LIMIT that is not a plain integer: a placeholder, an
            # expression. Clamping it means rewriting the parse tree, and
            # appending a second LIMIT produces invalid SQL, so refuse.
            raise SqlNotAllowed(
                "LIMIT must be a plain integer at the end of the statement"
            )
        return f"{raw} LIMIT {max_limit}", True, False

    value = int(match.group(1))
    if value <= max_limit:
        return raw, False, False

    start, end = match.span(1)
    return f"{raw[:start]}{max_limit}{raw[end:]}", False, True


def _has_top_level_limit(statement: Statement) -> bool:
    """A LIMIT belonging to the outer query rather than to a subquery.

    ``statement.tokens`` does not descend into parentheses, which is exactly
    the distinction needed here.
    """
    return any(
        token.ttype is T.Keyword and token.normalized.upper() == "LIMIT"
        for token in statement.tokens
    )
