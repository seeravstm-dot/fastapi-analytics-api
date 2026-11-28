"""A provider that cannot fail, because it never leaves the process.

Last in the chain. When every model endpoint is unreachable, the questions
people actually ask are a short list - revenue, top products, orders per day,
new customers - and matching those by keyword answers most of them. The rest
get an honest "I could not translate that right now" instead of a 502.

It is not clever and it is not meant to be. It is the difference between a
dashboard showing yesterday's top products during a provider outage and a
dashboard showing an error.
"""

from __future__ import annotations

import re

from .base import Completion, ProviderError

__all__ = ["TemplateProvider", "TEMPLATES"]

# Patterns match word *stems*: a leading \b and no trailing one, so "order"
# also matches "orders" and "выручк" also matches "выручка". The trailing
# boundary is the kind of detail that makes a template silently never fire.
#
#: ``(pattern, sql)``, tried in order. First match wins, so the specific
#: patterns come above the general ones.
TEMPLATES: tuple[tuple[str, str], ...] = (
    (
        r"\b(revenue|sales|выручк|оборот|продаж).*\b(categor|категор)",
        "SELECT c.name AS category, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue "
        "FROM order_items oi "
        "JOIN products p ON p.id = oi.product_id "
        "JOIN categories c ON c.id = p.category_id "
        "GROUP BY c.name ORDER BY revenue DESC",
    ),
    (
        r"\b(top|best|most|лучш|топ).*\b(product|товар|позиц)",
        "SELECT p.name AS product, SUM(oi.quantity) AS units, "
        "ROUND(SUM(oi.quantity * oi.unit_price), 2) AS revenue "
        "FROM order_items oi JOIN products p ON p.id = oi.product_id "
        "GROUP BY p.name ORDER BY revenue DESC",
    ),
    (
        r"\b(revenue|sales|выручк|продаж|оборот).*\b(month|месяц)",
        "SELECT strftime('%Y-%m', o.created_at) AS month, "
        "ROUND(SUM(o.total), 2) AS revenue "
        "FROM orders o WHERE o.status = 'paid' "
        "GROUP BY month ORDER BY month",
    ),
    (
        r"\b(revenue|sales|выручк|продаж|оборот)",
        "SELECT ROUND(SUM(total), 2) AS revenue, COUNT(*) AS orders "
        "FROM orders WHERE status = 'paid'",
    ),
    (
        r"\b(order|заказ).*\b(day|daily|день|дням|сутк)",
        "SELECT DATE(created_at) AS day, COUNT(*) AS orders, "
        "ROUND(SUM(total), 2) AS revenue "
        "FROM orders GROUP BY day ORDER BY day DESC",
    ),
    (
        r"\b(customer|client|клиент|покупател)",
        "SELECT cu.name AS customer, COUNT(o.id) AS orders, "
        "ROUND(SUM(o.total), 2) AS spent "
        "FROM customers cu JOIN orders o ON o.customer_id = cu.id "
        "GROUP BY cu.name ORDER BY spent DESC",
    ),
    (
        r"\b(order|заказ)",
        "SELECT status, COUNT(*) AS orders, ROUND(SUM(total), 2) AS revenue "
        "FROM orders GROUP BY status ORDER BY orders DESC",
    ),
)


class TemplateProvider:
    """Keyword-matched SQL, no network, no failure modes."""

    name = "template"

    def __init__(self, templates: tuple[tuple[str, str], ...] = TEMPLATES) -> None:
        self.templates = templates

    async def complete(self, prompt: str, *, timeout: float = 0.0) -> Completion:
        question = _extract_question(prompt).lower()

        for pattern, sql in self.templates:
            if re.search(pattern, question, re.IGNORECASE):
                return Completion(text=sql, provider=self.name)

        # Permanent: no retry and no other provider will help, because the
        # limitation is this provider's vocabulary, not a network condition.
        raise ProviderError(
            "no template matches this question", transient=False
        )


def _extract_question(prompt: str) -> str:
    """Pull the user's question back out of the assembled prompt.

    The prompt carries the schema as well, and matching keywords against the
    DDL would make every question look like it mentions orders.
    """
    marker = "Question:"
    if marker in prompt:
        return prompt.rsplit(marker, 1)[1].strip()
    return prompt
