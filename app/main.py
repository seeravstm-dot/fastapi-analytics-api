"""Entry point: seed the database if needed, build the chain, serve.

Seeding on first start is a convenience for the demo, not a migration
strategy. A real deployment points ``DATABASE_PATH`` at an existing analytics
database (or swaps :class:`app.db.Analytics` for a PostgreSQL connection with
a ``SELECT``-only role) and this branch never runs.
"""

from __future__ import annotations

import logging
from pathlib import Path

from .api import create_app
from .config import Settings, build_chain
from .db import Analytics, seed
from .nl2sql import Nl2Sql

log = logging.getLogger("main")


def build() -> object:
    settings = Settings.load()
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)-7s %(name)s %(message)s",
    )

    path = Path(settings.database_path)
    if path.exists():
        analytics = Analytics(path)
        log.info("opened %s", path)
    else:
        analytics = seed(path)
        log.info("seeded a new database at %s: %s", path, analytics.table_counts())

    chain = build_chain(settings)
    log.info("providers in order: %s", ", ".join(p.name for p in chain.providers))

    pipeline = Nl2Sql(analytics, chain, max_limit=settings.max_limit)
    return create_app(pipeline, analytics)


def main() -> None:
    """Run the server.

    ``build`` is a factory rather than a module-level ``app`` so that
    importing this module does not read the environment, open a database and
    fail. Under uvicorn directly::

        uvicorn app.main:build --factory --host 0.0.0.0 --port 8000
    """
    import uvicorn

    uvicorn.run(
        "app.main:build", factory=True, host="0.0.0.0", port=8000, log_config=None
    )


if __name__ == "__main__":
    main()
