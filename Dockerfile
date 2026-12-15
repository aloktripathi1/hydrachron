# HydraChron demo: embedded Kuzu graph restored from a committed snapshot. No LLM, no API keys, no secrets.
FROM python:3.11-slim
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 HYDRACHRON_KUZU=/srv/.cache/hydrachron.kuzu
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY requirements-demo.txt .
RUN pip install -r requirements-demo.txt
COPY tenure ./tenure
COPY app ./app
COPY configs ./configs
RUN useradd --create-home --uid 10001 app && mkdir -p /srv/.cache && python -m app.snapshot restore && chown -R app:app /srv
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8000')+'/healthz')" || exit 1
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --timeout-keep-alive 30"]
