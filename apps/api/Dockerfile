# Multi-stage production image: build deps, then slim runtime as non-root
FROM python:3.12-slim AS build
WORKDIR /app
COPY pyproject.toml ./
RUN pip install --no-cache-dir fastapi "uvicorn[standard]" pydantic httpx "sqlalchemy[asyncio]" \
    asyncpg aiosqlite redis pymongo celery boto3 PyJWT python-multipart tiktoken
FROM python:3.12-slim
WORKDIR /app
COPY --from=build /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=build /usr/local/bin /usr/local/bin
COPY apps/api/aegis ./aegis
COPY apps/worker ./apps/worker
COPY skills ./skills
RUN useradd -m aegis && chown -R aegis /app
USER aegis
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["uvicorn", "aegis.main:app", "--host", "0.0.0.0", "--port", "8000"]
