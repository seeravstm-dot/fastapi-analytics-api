"""The HTTP surface: status codes a caller can act on without reading the body."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.db import seed
from app.nl2sql import Nl2Sql
from app.providers.base import Completion, ProviderError
from app.providers.fallback import ProviderChain
from app.providers.template import TemplateProvider


class Canned:
    name = "canned"

    def __init__(self, text: str) -> None:
        self.text = text

    async def complete(self, prompt: str, *, timeout: float = 0.0) -> Completion:
        return Completion(text=self.text, provider=self.name)


class Down:
    name = "down"

    async def complete(self, prompt: str, *, timeout: float = 0.0) -> Completion:
        raise ProviderError("HTTP 503", transient=False)


@pytest.fixture
def analytics():
    with seed(":memory:", customers=20, orders=60) as database:
        yield database


def client_for(provider, analytics) -> TestClient:
    pipeline = Nl2Sql(analytics, ProviderChain([provider], attempts_per_provider=1))
    return TestClient(create_app(pipeline, analytics))


@pytest.fixture
def client(analytics) -> TestClient:
    return client_for(TemplateProvider(), analytics)


# -------------------------------------------------------------------- basics


def test_health_lists_the_providers(client: TestClient) -> None:
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["providers"] == ["template"]


def test_schema_returns_the_ddl_and_the_row_counts(client: TestClient) -> None:
    body = client.get("/schema").json()

    assert "CREATE TABLE IF NOT EXISTS orders" in body["ddl"]
    assert body["row_counts"]["orders"] == 60
    assert "order_items" in body["tables"]


def test_a_question_returns_rows_and_the_sql(client: TestClient) -> None:
    response = client.post("/query", json={"question": "revenue by category"})

    assert response.status_code == 200
    body = response.json()
    assert body["provider"] == "template"
    assert body["columns"][0] == "category"
    assert body["row_count"] > 0
    assert body["sql"].startswith("SELECT")


def test_the_response_says_whether_a_limit_was_added(client: TestClient) -> None:
    body = client.post("/query", json={"question": "revenue by category"}).json()

    assert body["limit_added"] is True


# ----------------------------------------------------------------- 422 cases


def test_a_question_no_provider_can_answer_is_503(client: TestClient) -> None:
    """With only the template provider configured, a question outside its
    vocabulary means nothing answered - which is a 503, not a bad request."""
    response = client.post("/query", json={"question": "what is the meaning of life"})

    assert response.status_code == 503


def test_refused_sql_is_422_and_is_returned(analytics) -> None:
    client = client_for(Canned("DELETE FROM orders"), analytics)

    response = client.post("/query", json={"question": "clean up"})

    assert response.status_code == 422
    body = response.json()
    assert body["refused_sql"] == "DELETE FROM orders"
    assert body["error"]


def test_an_empty_question_is_rejected_by_validation(client: TestClient) -> None:
    assert client.post("/query", json={"question": ""}).status_code == 422


def test_an_overlong_question_is_rejected_by_validation(client: TestClient) -> None:
    assert client.post("/query", json={"question": "x" * 2000}).status_code == 422


def test_a_missing_field_is_rejected(client: TestClient) -> None:
    assert client.post("/query", json={}).status_code == 422


# ----------------------------------------------------------------- 503 cases


def test_every_provider_down_is_503_with_retry_after(analytics) -> None:
    """The one status worth retrying, and it says so."""
    client = client_for(Down(), analytics)

    response = client.post("/query", json={"question": "revenue"})

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "30"
    assert "down: HTTP 503" in response.json()["attempts"]


def test_the_data_survives_a_refused_statement(analytics) -> None:
    before = analytics.table_counts()
    client = client_for(Canned("DROP TABLE orders"), analytics)

    client.post("/query", json={"question": "drop it"})

    assert analytics.table_counts() == before


# ------------------------------------------------------------------- charts


def test_the_chart_route_returns_a_png(client: TestClient) -> None:
    response = client.post("/query.png", json={"question": "revenue by category"})

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_the_chart_route_reports_the_sql_it_drew(client: TestClient) -> None:
    """A picture without its query is not auditable."""
    response = client.post("/query.png", json={"question": "revenue by category"})

    assert "SELECT" in response.headers["X-Generated-Sql"]


def test_an_unplottable_result_is_422_not_an_empty_image(analytics) -> None:
    # Two measures and no dimension: plotting one against row position would
    # be a picture that says nothing true.
    client = client_for(
        Canned("SELECT COUNT(*) AS n, SUM(total) AS total FROM orders"), analytics
    )

    response = client.post("/query.png", json={"question": "count"})

    assert response.status_code == 422
    assert "label column" in response.json()["error"]
