.PHONY: install test lint demo run seed clean

install:
	python -m pip install -r requirements-dev.txt

test:
	python -m pytest

lint:
	python -m ruff check .

# Questions in words, then the statements the guard refuses. No API key.
demo:
	python -m demo.ask

run:
	python -m app.main

seed:
	python -c "from app.db import seed; print(seed('data/analytics.db').table_counts())"

clean:
	rm -rf data .pytest_cache .ruff_cache
