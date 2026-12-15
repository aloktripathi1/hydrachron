# HydraChron demo: embedded Kuzu graph restored from a committed snapshot, no LLM, no API keys.
FROM python:3.11-slim
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HYDRACHRON_KUZU=/srv/.cache/hydrachron.kuzu
COPY requirements-demo.txt .
RUN pip install -r requirements-demo.txt
COPY tenure ./tenure
COPY app ./app
COPY configs ./configs
COPY pyproject.toml .
# restore the snapshot into embedded Kuzu at build time so the first request is instant
RUN python -m app.snapshot restore
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
