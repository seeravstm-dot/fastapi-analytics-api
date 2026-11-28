"""The SQL guard.

Every test here is a statement someone could plausibly end up sending at a
database, either because a model generated it or because a user talked a model
into generating it. The ones that must pass are ordinary analytics; the ones
that must fail are the reasons the guard exists.
"""

from __future__ import annotations

import pytest

from app.security.sql_guard import (
    DEFAULT_MAX_LIMIT,
    SqlNotAllowed,
    guard,
)

TABLES = frozenset({"orders", "order_items", "products", "customers", "categories"})


def ok(sql: str, **kwargs):
    return guard(sql, allowed_tables=TABLES, **kwargs)


def refused(sql: str, match: str | None = None, **kwargs):
    with pytest.raises(SqlNotAllowed, match=match) as excinfo:
        guard(sql, allowed_tables=TABLES, **kwargs)
    return excinfo.value


# ----------------------------------------------------------- ordinary queries


def test_a_plain_select_passes() -> None:
    result = ok("SELECT id, total FROM orders")

    assert result.sql == f"SELECT id, total FROM orders LIMIT {DEFAULT_MAX_LIMIT}"
    assert result.tables == {"orders"}


def test_an_aggregate_with_a_join_passes() -> None:
    result = ok(
        """
        SELECT c.name, SUM(oi.quantity * oi.price) AS revenue
          FROM order_items oi
          JOIN products p ON p.id = oi.product_id
          JOIN categories c ON c.id = p.category_id
         GROUP BY c.name
         ORDER BY revenue DESC
         LIMIT 10
        """
    )

    assert result.tables == {"order_items", "products", "categories"}
    assert result.limit_added is False


def test_every_join_flavour_is_recognised() -> None:
    result = ok(
        "SELECT 1 FROM orders o "
        "LEFT JOIN order_items oi ON oi.order_id = o.id "
        "INNER JOIN products p ON p.id = oi.product_id "
        "CROSS JOIN categories c"
    )

    assert result.tables == {"orders", "order_items", "products", "categories"}


def test_a_subquery_is_fine() -> None:
    result = ok(
        "SELECT * FROM (SELECT customer_id, COUNT(*) AS n FROM orders "
        "GROUP BY customer_id) AS t"
    )

    assert "orders" in result.tables


def test_a_cte_can_select_from_itself() -> None:
    """The CTE name is not a table, and must not have to be on the allowlist."""
    result = ok(
        "WITH recent AS (SELECT * FROM orders WHERE created_at > '2026-01-01') "
        "SELECT COUNT(*) FROM recent"
    )

    assert "orders" in result.tables


def test_several_ctes_work() -> None:
    result = ok(
        "WITH a AS (SELECT id FROM orders), b AS (SELECT id FROM products) "
        "SELECT * FROM a JOIN b ON a.id = b.id"
    )

    assert {"orders", "products"} <= result.tables


def test_a_quoted_identifier_passes() -> None:
    assert ok('SELECT * FROM "orders"').tables == {"orders"}


def test_a_column_named_comment_is_not_a_keyword_problem() -> None:
    """Banning the word COMMENT would cost this query for nothing."""
    assert ok("SELECT comment FROM orders").tables == {"orders"}


def test_the_replace_function_is_allowed() -> None:
    """REPLACE() is an ordinary string function; REPLACE INTO is the dangerous
    one, and that is caught by INTO."""
    ok("SELECT REPLACE(name, 'a', 'b') FROM products")


def test_a_trailing_semicolon_is_tolerated() -> None:
    assert ok("SELECT 1 FROM orders;").sql.endswith(f"LIMIT {DEFAULT_MAX_LIMIT}")


def test_case_and_whitespace_do_not_matter() -> None:
    ok("  select   ID  from   OrDeRs  ")


# ------------------------------------------------------------ one statement


def test_a_second_statement_is_refused() -> None:
    refused("SELECT 1 FROM orders; DROP TABLE orders", match="only one statement")


def test_a_second_statement_hidden_after_a_comment_is_refused() -> None:
    refused("SELECT 1 FROM orders -- ; DROP TABLE orders", match="comments")


def test_three_statements_are_refused() -> None:
    error = refused("SELECT 1 FROM orders; SELECT 2 FROM orders; SELECT 3 FROM orders")
    assert "got 3" in str(error)


def test_an_empty_statement_is_refused() -> None:
    refused("", match="empty")
    refused("   ", match="empty")
    refused(";", match="empty")


# ----------------------------------------------------------------- comments


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1 FROM orders -- a line comment",
        "SELECT /* inline */ 1 FROM orders",
        "SELECT 1 FROM orders /* multi\nline */",
        "-- leading\nSELECT 1 FROM orders",
    ],
)
def test_comments_are_refused(sql: str) -> None:
    refused(sql, match="comments are not allowed")


def test_a_double_dash_inside_a_string_is_not_a_comment() -> None:
    """A product name can legitimately contain two dashes."""
    ok("SELECT * FROM products WHERE name = 'A--B'")


# ------------------------------------------------------------ write keywords


@pytest.mark.parametrize(
    ("sql", "word"),
    [
        ("DELETE FROM orders", "DELETE"),
        ("UPDATE orders SET total = 0", "UPDATE"),
        ("INSERT INTO orders (id) VALUES (1)", "INSERT"),
        ("DROP TABLE orders", "DROP"),
        ("TRUNCATE TABLE orders", "TRUNCATE"),
        ("ALTER TABLE orders ADD COLUMN x INT", "ALTER"),
        ("CREATE TABLE evil (id INT)", "CREATE"),
        ("GRANT ALL ON orders TO public", "GRANT"),
        ("VACUUM", "VACUUM"),
        ("PRAGMA table_info(orders)", "PRAGMA"),
        ("ATTACH DATABASE '/tmp/x.db' AS x", "ATTACH"),
    ],
)
def test_write_and_admin_statements_are_refused(sql: str, word: str) -> None:
    error = refused(sql)
    assert word in str(error)


def test_a_delete_inside_a_cte_is_refused() -> None:
    """A real PostgreSQL statement, and a real way past a check that only
    looks at how the statement starts."""
    refused(
        "WITH gone AS (DELETE FROM orders RETURNING *) SELECT COUNT(*) FROM gone",
        match="DELETE",
    )


def test_an_update_inside_a_cte_is_refused() -> None:
    refused(
        "WITH bumped AS (UPDATE products SET price = price * 2 RETURNING *) "
        "SELECT * FROM bumped",
        match="UPDATE",
    )


def test_a_select_into_is_refused() -> None:
    refused("SELECT * INTO new_orders FROM orders", match="INTO")


def test_an_outfile_write_is_refused() -> None:
    refused("SELECT * FROM orders INTO OUTFILE '/tmp/dump.csv'")


def test_set_role_is_refused() -> None:
    """Otherwise a read-only role escalates itself and the role-based defence
    stops being a defence."""
    refused("SET ROLE postgres", match="SET")


def test_a_union_select_is_allowed_if_the_tables_are() -> None:
    """UNION is not an attack by itself; reading an unlisted table is."""
    ok("SELECT id FROM orders UNION SELECT id FROM products")


def test_a_union_to_an_unlisted_table_is_refused() -> None:
    refused("SELECT id FROM orders UNION SELECT id FROM secrets", match="allowlist")


# ----------------------------------------------------------- SELECT only


@pytest.mark.parametrize("sql", ["EXPLAIN SELECT 1 FROM orders", "SHOW TABLES"])
def test_non_select_statements_are_refused(sql: str) -> None:
    refused(sql)


def test_a_bare_select_without_a_table_passes() -> None:
    """Useful for health checks and harmless."""
    assert ok("SELECT 1").tables == frozenset()


# -------------------------------------------------------------- the allowlist


def test_an_unlisted_table_is_refused() -> None:
    error = refused("SELECT * FROM users", match="allowlist")
    assert "users" in str(error)


def test_the_error_names_what_is_allowed() -> None:
    """A refusal a caller cannot act on just generates a support question."""
    error = refused("SELECT * FROM users")
    assert "orders" in str(error)


def test_an_unlisted_table_in_a_join_is_refused() -> None:
    refused("SELECT * FROM orders JOIN auth_tokens a ON a.id = orders.id", match="allowlist")


def test_an_unlisted_table_in_a_subquery_is_refused() -> None:
    refused("SELECT * FROM (SELECT * FROM api_keys) t", match="allowlist")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM sqlite_master",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM pg_catalog.pg_user",
        "SELECT * FROM pg_shadow",
        "SELECT * FROM performance_schema.users",
    ],
)
def test_system_catalogues_are_refused(sql: str) -> None:
    refused(sql, match="system object|allowlist")


def test_the_allowlist_is_case_insensitive() -> None:
    ok("SELECT * FROM ORDERS")
    ok("SELECT * FROM Orders")


def test_an_empty_allowlist_refuses_everything_with_a_table() -> None:
    with pytest.raises(SqlNotAllowed, match="allowlist"):
        guard("SELECT * FROM orders", allowed_tables=frozenset())


# ----------------------------------------------------------------- functions


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT pg_ls_dir('/')",
        "SELECT lo_import('/etc/passwd')",
        "SELECT * FROM orders WHERE id = 1 AND pg_sleep(10) IS NULL",
        "SELECT load_file('/etc/passwd')",
        "SELECT readfile('/etc/passwd')",
        "SELECT load_extension('evil.so')",
    ],
)
def test_filesystem_and_network_functions_are_refused(sql: str) -> None:
    refused(sql, match="not allowed")


def test_ordinary_aggregate_functions_pass() -> None:
    ok(
        "SELECT COUNT(*), SUM(total), AVG(total), MIN(total), MAX(total), "
        "COALESCE(discount, 0) FROM orders"
    )


def test_a_column_named_like_a_banned_function_passes() -> None:
    """``sleep`` is only dangerous as a call; as a column it is a column."""
    ok("SELECT sleep FROM orders")


# --------------------------------------------------------------------- limits


def test_a_limit_is_appended_when_missing() -> None:
    result = ok("SELECT * FROM orders")

    assert result.limit_added is True
    assert result.sql.endswith("LIMIT 1000")


def test_an_acceptable_limit_is_left_alone() -> None:
    result = ok("SELECT * FROM orders LIMIT 50")

    assert result.sql == "SELECT * FROM orders LIMIT 50"
    assert (result.limit_added, result.limit_clamped) == (False, False)


def test_an_excessive_limit_is_clamped() -> None:
    result = ok("SELECT * FROM orders LIMIT 5000000")

    assert result.sql == "SELECT * FROM orders LIMIT 1000"
    assert result.limit_clamped is True


def test_the_maximum_is_configurable() -> None:
    assert ok("SELECT * FROM orders", max_limit=5).sql.endswith("LIMIT 5")
    assert ok("SELECT * FROM orders LIMIT 99", max_limit=5).sql.endswith("LIMIT 5")


def test_limit_with_offset_is_handled() -> None:
    result = ok("SELECT * FROM orders LIMIT 20 OFFSET 40")

    assert result.sql == "SELECT * FROM orders LIMIT 20 OFFSET 40"


def test_an_excessive_limit_with_offset_is_clamped() -> None:
    result = ok("SELECT * FROM orders LIMIT 90000 OFFSET 40")

    assert result.sql == "SELECT * FROM orders LIMIT 1000 OFFSET 40"


def test_a_limit_inside_a_subquery_gets_an_outer_limit() -> None:
    """The inner LIMIT bounds the subquery, not the result the caller gets."""
    result = ok("SELECT * FROM (SELECT * FROM orders LIMIT 5) t")

    assert result.limit_added is True
    assert result.sql.endswith("LIMIT 1000")


def test_a_non_integer_top_level_limit_is_refused() -> None:
    """Appending a second LIMIT would be invalid SQL and clamping would mean
    rewriting the parse tree, so refusing is the honest answer."""
    refused("SELECT * FROM orders LIMIT ?", match="plain integer")


def test_a_limit_keyword_is_matched_case_insensitively() -> None:
    assert ok("select * from orders limit 7").sql.endswith("limit 7")
