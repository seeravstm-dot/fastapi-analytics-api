"""HTTP surface.

Status codes are chosen so a caller can act on them without reading the body:

* **422** - the question could not be turned into SQL that is allowed to run.
  A client-side problem: rephrase. Not 400, because the request itself was
  well-formed, and not 500, because nothing went wrong on the server.
* **503** - every model provider failed. A server-side problem that may clear
  on its own, so it is the one status worth retrying, and it carries
  ``Retry-After``.
* **500** - a bug. Nothing here returns it deliberately.

The refused SQL is returned with a 422. It is the model's output about the
caller's own question, it is what makes the error actionable, and the guard
has already established it never ran.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .charts import ChartUnavailable, render_bar_chart
from .db import DDL, Analytics
from .nl2sql import Answer, Nl2Sql, QuestionRefused
from .providers.fallback import AllProvidersFailed

__all__ = ["create_app"]

log = logging.getLogger("api")


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1_000, examples=["revenue by category"])
    chart: bool = Field(default=False, description="also render a PNG bar chart")


class QueryResponse(BaseModel):
    question: str
    sql: str
    provider: str
    columns: list[str]
    rows: list[list[object]]
    row_count: int
    limit_added: bool = False
    limit_clamped: bool = False
    fell_back: bool = False
    failed_providers: list[str] = Field(default_factory=list)


def to_response(answer: Answer) -> QueryResponse:
    return QueryResponse(
        question=answer.question,
        sql=answer.sql,
        provider=answer.provider,
        columns=answer.result.columns,
        rows=answer.result.rows,
        row_count=answer.result.row_count,
        limit_added=answer.limit_added,
        limit_clamped=answer.limit_clamped,
        fell_back=answer.fell_back,
        failed_providers=list(answer.attempts),
    )


def create_app(pipeline: Nl2Sql, analytics: Analytics | None = None) -> FastAPI:
    app = FastAPI(
        title="analytics api",
        summary="Ask a question in words, get rows back",
        version="0.1.0",
    )
    analytics = analytics or pipeline.analytics

    @app.post("/query", response_model=QueryResponse, responses={422: {}, 503: {}})
    async def query(request: QueryRequest) -> Response:
        try:
            answer = await pipeline.ask(request.question)
        except QuestionRefused as exc:
            return JSONResponse(
                status_code=422,
                content={"error": str(exc), "refused_sql": exc.sql},
            )
        except AllProvidersFailed as exc:
            log.error("no provider answered: %s", exc)
            return JSONResponse(
                status_code=503,
                content={
                    "error": "no model provider is reachable",
                    "attempts": [f"{a.provider}: {a.error}" for a in exc.attempts],
                },
                headers={"Retry-After": "30"},
            )

        return JSONResponse(status_code=200, content=to_response(answer).model_dump())

    @app.post("/query.png")
    async def query_chart(request: QueryRequest) -> Response:
        """The same question, answered as a chart.

        A separate route rather than a flag on /query: a PNG and a JSON body
        are different content types, and one endpoint that returns either
        depending on a boolean is unpleasant to consume.
        """
        try:
            answer = await pipeline.ask(request.question)
        except QuestionRefused as exc:
            return JSONResponse(status_code=422, content={"error": str(exc)})
        except AllProvidersFailed:
            return JSONResponse(
                status_code=503,
                content={"error": "no model provider is reachable"},
                headers={"Retry-After": "30"},
            )

        try:
            png = render_bar_chart(answer.result, title=answer.question)
        except ChartUnavailable as exc:
            # The rows are fine; only the picture is not possible. Saying so
            # beats returning an empty image.
            return JSONResponse(status_code=422, content={"error": str(exc)})

        return Response(
            content=png,
            media_type="image/png",
            headers={"X-Generated-Sql": answer.sql.replace("\n", " ")[:900]},
        )

    @app.get("/schema")
    async def schema() -> dict[str, object]:
        """The structure the model is told about, and the row counts.

        Same string that goes into the prompt, so what the model is told
        cannot drift from what exists.
        """
        return {
            "ddl": DDL.strip(),
            "tables": sorted(pipeline.allowed_tables),
            "row_counts": analytics.table_counts(),
        }

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "providers": [p.name for p in pipeline.chain.providers],
        }

    return app
