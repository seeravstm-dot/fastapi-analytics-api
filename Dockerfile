FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
# matplotlib is only needed for the chart route; it is in requirements-dev
# and installed here so the image can serve /query.png.
RUN pip install -r requirements.txt matplotlib

COPY app/ ./app/
COPY demo/ ./demo/
COPY pyproject.toml .

VOLUME ["/app/data"]
EXPOSE 8000

CMD ["python", "-m", "demo.ask"]
