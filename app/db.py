"""Schema, a deterministic seed, and the read-only connection queries run on.

The seed is deterministic on purpose: the same `--seed` produces the same
database, so a number in the README is reproducible and a failing test can be
reproduced rather than retried. That is also why there is no Faker dependency -
a 60-line generator with a fixed LCG is smaller, has no dependency, and never
changes its output between library versions.

The DDL is also the prompt. :data:`DDL` is handed to the model verbatim, so
the structure the model is told about cannot drift from the structure that
exists - which is the usual cause of generated SQL referencing a column that
was renamed six months ago.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

__all__ = ["DDL", "ALLOWED_TABLES", "Analytics", "seed", "QueryResult"]

DDL = """
CREATE TABLE IF NOT EXISTS categories (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS customers (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL,
    city       TEXT NOT NULL,
    created_at TEXT NOT NULL          -- ISO-8601 UTC
);

CREATE TABLE IF NOT EXISTS products (
    id          INTEGER PRIMARY KEY,
    name        TEXT    NOT NULL,
    category_id INTEGER NOT NULL REFERENCES categories(id),
    price       REAL    NOT NULL,
    in_stock    INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    id          INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    status      TEXT    NOT NULL,     -- paid | pending | cancelled
    total       REAL    NOT NULL,
    created_at  TEXT    NOT NULL      -- ISO-8601 UTC
);

CREATE TABLE IF NOT EXISTS order_items (
    id         INTEGER PRIMARY KEY,
    order_id   INTEGER NOT NULL REFERENCES orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    quantity   INTEGER NOT NULL,
    unit_price REAL    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_orders_created ON orders (created_at);
CREATE INDEX IF NOT EXISTS idx_items_order    ON order_items (order_id);
"""

#: The only tables a generated statement may read. Passed to the SQL guard.
ALLOWED_TABLES = frozenset({"categories", "customers", "products", "orders", "order_items"})

CATEGORY_NAMES = (
    "Coffee",
    "Tea",
    "Bakery",
    "Equipment",
    "Syrups",
)

PRODUCT_WORDS = (
    "Ethiopia Yirgacheffe", "Colombia Huila", "Brazil Santos", "Kenya AA",
    "Sencha", "Earl Grey", "Pu-erh", "Jasmine Pearls",
    "Croissant", "Cinnamon Bun", "Sourdough Loaf", "Almond Tart",
    "Hand Grinder", "V60 Dripper", "Scale 2kg", "Milk Jug",
    "Vanilla Syrup", "Caramel Syrup", "Hazelnut Syrup", "Lavender Syrup",
)

CITIES = ("Moscow", "Saint Petersburg", "Kazan", "Novosibirsk", "Sochi", "Yekaterinburg")
FIRST = ("Anna", "Boris", "Vera", "Gleb", "Dina", "Egor", "Zoya", "Ivan", "Kira", "Lev")
LAST = ("Antonov", "Belov", "Volkov", "Gusev", "Dmitriev", "Ershov", "Zotov", "Ilyin")


class _Rng:
    """A fixed linear congruential generator.

    ``random.Random`` would do, but its stream is a Python implementation
    detail; this one is pinned so the seeded database is identical on any
    version and the figures in the README stay true.
    """

    def __init__(self, seed: int = 42) -> None:
        self.state = seed & 0xFFFFFFFF

    def next(self) -> int:
        self.state = (1_103_515_245 * self.state + 12_345) & 0x7FFFFFFF
        return self.state

    def below(self, n: int) -> int:
        """Uniform in ``[0, n)``, using the high bits.

        An LCG's low-order bits are barely random - bit 0 alternates, bit 1
        has period 4 - so ``next() % n`` for a small ``n`` produces a visible
        pattern. Taking it modulo 6 gave three of the six statuses and no
        'pending' rows at all, and modulo 8 gave every customer the same
        surname. Shifting first uses the bits that actually vary.
        """
        return ((self.next() >> 16) & 0x7FFF) % n

    def between(self, low: int, high: int) -> int:
        return low + self.below(high - low + 1)

    def pick(self, items: tuple[str, ...]) -> str:
        return items[self.below(len(items))]


@dataclass(frozen=True, slots=True)
class QueryResult:
    columns: list[str]
    rows: list[list[object]]

    @property
    def row_count(self) -> int:
        return len(self.rows)


class Analytics:
    """Read-only access to the analytics database.

    ``query_only`` is the first line of defence, and the reason the SQL guard
    is described as the second. SQLite refuses any write on this connection at
    the engine level, so a statement that gets past the guard still cannot
    change anything. On PostgreSQL the equivalent is a role with ``SELECT``
    and nothing else, and the deployment notes say so.
    """

    def __init__(self, path: str | Path = ":memory:", *, read_only: bool = True) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(
            str(path), timeout=15.0, isolation_level=None, check_same_thread=False
        )
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(DDL)
        if read_only:
            self.conn.execute("PRAGMA query_only=ON")

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Analytics:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def run(self, sql: str, *, timeout_rows: int = 5_000) -> QueryResult:
        cursor = self.conn.execute(sql)
        rows = cursor.fetchmany(timeout_rows)
        columns = [d[0] for d in cursor.description] if cursor.description else []
        return QueryResult(columns=columns, rows=[list(row) for row in rows])

    def table_counts(self) -> dict[str, int]:
        return {
            name: int(self.conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
            for name in sorted(ALLOWED_TABLES)
        }


def seed(
    path: str | Path = ":memory:",
    *,
    customers: int = 120,
    orders: int = 900,
    rng_seed: int = 42,
) -> Analytics:
    """Create and fill a database. Same arguments, same bytes, every run."""
    analytics = Analytics(path, read_only=False)
    conn = analytics.conn
    rng = _Rng(rng_seed)

    conn.execute("BEGIN")
    conn.executemany(
        "INSERT OR IGNORE INTO categories (id, name) VALUES (?, ?)",
        [(i + 1, name) for i, name in enumerate(CATEGORY_NAMES)],
    )
    conn.executemany(
        "INSERT OR IGNORE INTO products (id, name, category_id, price, in_stock) "
        "VALUES (?, ?, ?, ?, ?)",
        [
            (
                i + 1,
                name,
                i // 4 + 1,  # four products per category, in order
                round(2.5 + rng.below(4_000) / 100, 2),
                rng.between(0, 200),
            )
            for i, name in enumerate(PRODUCT_WORDS)
        ],
    )
    conn.executemany(
        "INSERT OR IGNORE INTO customers (id, name, city, created_at) VALUES (?, ?, ?, ?)",
        [
            (
                i + 1,
                f"{rng.pick(FIRST)} {rng.pick(LAST)}",
                rng.pick(CITIES),
                _day(rng.between(0, 540)),
            )
            for i in range(customers)
        ],
    )

    product_prices = {
        row["id"]: row["price"] for row in conn.execute("SELECT id, price FROM products")
    }
    statuses = ("paid", "paid", "paid", "paid", "pending", "cancelled")
    item_id = 0

    for order_id in range(1, orders + 1):
        status = statuses[rng.below(len(statuses))]
        created = _day(rng.between(0, 180))
        line_count = rng.between(1, 4)
        total = 0.0
        items = []

        for _ in range(line_count):
            product_id = rng.between(1, len(PRODUCT_WORDS))
            quantity = rng.between(1, 5)
            unit_price = product_prices[product_id]
            total += quantity * unit_price
            item_id += 1
            items.append((item_id, order_id, product_id, quantity, unit_price))

        conn.execute(
            "INSERT INTO orders (id, customer_id, status, total, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (order_id, rng.between(1, customers), status, round(total, 2), created),
        )
        conn.executemany(
            "INSERT INTO order_items (id, order_id, product_id, quantity, unit_price) "
            "VALUES (?, ?, ?, ?, ?)",
            items,
        )

    conn.execute("COMMIT")
    conn.execute("PRAGMA query_only=ON")
    return analytics


def _day(days_ago: int) -> str:
    """An ISO date `days_ago` before a fixed reference date.

    Fixed rather than "today" so the seeded data does not shift under the
    tests every midnight.
    """
    import datetime as dt

    reference = dt.date(2026, 11, 1)
    return (reference - dt.timedelta(days=days_ago)).isoformat()
