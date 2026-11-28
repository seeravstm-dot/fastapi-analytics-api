"""The seeded data and the chart renderer.

The seed tests exist because a demo whose numbers are wrong is worse than no
demo: someone reads "revenue by category" off the README and believes it.
They also pin the distribution, which is how the generator's bias was found -
modulo a small number on a linear congruential generator produced three of six
order statuses and one surname for every customer.
"""

from __future__ import annotations

import pytest

from app.charts import ChartUnavailable, pick_columns, render_bar_chart
from app.db import QueryResult, seed


@pytest.fixture(scope="module")
def database():
    with seed(":memory:") as analytics:
        yield analytics


# ----------------------------------------------------------------- the seed


def test_the_seed_is_reproducible() -> None:
    """Same arguments, same bytes. A figure in the README stays true, and a
    failing test can be reproduced rather than retried."""
    first = seed(":memory:", customers=20, orders=50)
    second = seed(":memory:", customers=20, orders=50)

    query = "SELECT ROUND(SUM(total), 2), COUNT(*) FROM orders"
    assert first.run(query).rows == second.run(query).rows


def test_a_different_seed_gives_different_data() -> None:
    query = "SELECT ROUND(SUM(total), 2) FROM orders"
    a = seed(":memory:", customers=20, orders=50, rng_seed=1).run(query).rows
    b = seed(":memory:", customers=20, orders=50, rng_seed=2).run(query).rows

    assert a != b


def test_every_table_is_populated(database) -> None:
    counts = database.table_counts()

    assert counts["categories"] == 5
    assert counts["products"] == 20
    assert counts["customers"] == 120
    assert counts["orders"] == 900
    assert counts["order_items"] > 900  # at least one line per order


def test_all_three_order_statuses_occur(database) -> None:
    """The generator's low bits used to give only three of six statuses, so
    'pending' never appeared and the demo quietly lied."""
    statuses = {row[0] for row in database.run("SELECT DISTINCT status FROM orders").rows}

    assert statuses == {"paid", "pending", "cancelled"}


def test_names_and_cities_are_actually_varied(database) -> None:
    surnames = database.run(
        "SELECT COUNT(DISTINCT SUBSTR(name, INSTR(name, ' ') + 1)) FROM customers"
    ).rows[0][0]
    cities = database.run("SELECT COUNT(DISTINCT city) FROM customers").rows[0][0]

    assert surnames >= 8
    assert cities >= 5


def test_orders_are_spread_over_the_customers(database) -> None:
    busiest = database.run(
        "SELECT COUNT(*) FROM orders GROUP BY customer_id ORDER BY COUNT(*) DESC LIMIT 1"
    ).rows[0][0]

    assert busiest < 60  # not one customer holding a third of the orders


def test_order_totals_agree_with_their_items(database) -> None:
    """If these disagree, every revenue figure the demo prints is wrong."""
    mismatches = database.run(
        "SELECT o.id FROM orders o JOIN ("
        "  SELECT order_id, ROUND(SUM(quantity * unit_price), 2) AS computed "
        "    FROM order_items GROUP BY order_id"
        ") i ON i.order_id = o.id "
        " WHERE ABS(o.total - i.computed) > 0.011 LIMIT 5"
    ).rows

    assert mismatches == []


def test_every_order_item_points_at_a_real_product(database) -> None:
    orphans = database.run(
        "SELECT COUNT(*) FROM order_items oi "
        " LEFT JOIN products p ON p.id = oi.product_id WHERE p.id IS NULL"
    ).rows[0][0]

    assert orphans == 0


def test_dates_are_iso_and_in_range(database) -> None:
    row = database.run("SELECT MIN(created_at), MAX(created_at) FROM orders").rows[0]

    assert row[0] < row[1]
    assert row[1] <= "2026-11-01"


def test_the_connection_is_read_only(database) -> None:
    import sqlite3

    with pytest.raises(sqlite3.OperationalError):
        database.conn.execute("UPDATE orders SET total = 0")


def test_run_returns_column_names(database) -> None:
    result = database.run("SELECT status AS s, COUNT(*) AS n FROM orders GROUP BY s")

    assert result.columns == ["s", "n"]
    assert result.row_count == 3


# ---------------------------------------------------------------- the charts


def result_of(columns: list[str], rows: list[list[object]]) -> QueryResult:
    return QueryResult(columns=columns, rows=rows)


def test_a_label_and_a_value_column_are_found() -> None:
    assert pick_columns(result_of(["category", "revenue"], [["Tea", 10.0]])) == (0, 1)


def test_the_columns_can_be_the_other_way_round() -> None:
    assert pick_columns(result_of(["revenue", "category"], [[10.0, "Tea"]])) == (1, 0)


def test_numeric_detection_is_by_value_not_by_name() -> None:
    """An alias called revenue can still hold a string."""
    with pytest.raises(ChartUnavailable, match="no numeric column"):
        pick_columns(result_of(["category", "revenue"], [["Tea", "ten"]]))


def test_no_rows_cannot_be_plotted() -> None:
    with pytest.raises(ChartUnavailable, match="no rows"):
        pick_columns(result_of(["category", "revenue"], []))


def test_one_column_cannot_be_plotted() -> None:
    with pytest.raises(ChartUnavailable, match="needs a label column"):
        pick_columns(result_of(["n"], [[42]]))


def test_all_numeric_cannot_be_plotted() -> None:
    with pytest.raises(ChartUnavailable, match="no label column"):
        pick_columns(result_of(["orders", "revenue"], [[5, 10.0]]))


def test_a_png_is_produced() -> None:
    png = render_bar_chart(
        result_of(["category", "revenue"], [["Tea", 10.0], ["Coffee", 25.5]]),
        title="revenue by category",
    )

    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png) > 1_000


def test_many_rows_are_truncated_rather_than_refused() -> None:
    rows = [[f"row {i}", float(i)] for i in range(200)]

    png = render_bar_chart(result_of(["label", "value"], rows))

    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_integers_plot_as_well_as_floats() -> None:
    png = render_bar_chart(result_of(["status", "orders"], [["paid", 586]]))

    assert png[:8] == b"\x89PNG\r\n\x1a\n"
