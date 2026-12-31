FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml experiments.yaml ./
COPY src ./src
COPY scripts ./scripts
RUN pip install --no-cache-dir --no-deps .

RUN useradd --create-home app
USER app

EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=3s --start-period=20s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')"

# One process: several uvicorn workers would each race to create the tables.
# FastAPI's thread pool still serves requests concurrently.
CMD ["uvicorn", "abtest.service:app", "--host", "0.0.0.0", "--port", "8000"]
