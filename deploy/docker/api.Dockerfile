# syntax=docker/dockerfile:1
# Build context: repository root.
FROM python:3.13-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.12.23 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
COPY packages/engine/pyproject.toml packages/engine/pyproject.toml
COPY packages/knowledge/pyproject.toml packages/knowledge/pyproject.toml
COPY services/api/pyproject.toml services/api/pyproject.toml
# The third-party dependencies first, from the manifests only: this layer (the slow one, minutes) is rebuilt only when
# a dependency changes, and the layer cache serves it for every other commit. The workspace packages are not installed here.
RUN uv sync --frozen --no-dev --no-editable --no-install-workspace --package minerva-api
COPY packages packages
COPY services services
# Non-editable install of the API and its workspace packages, without dev tools (the dependencies are already there).
RUN uv sync --frozen --no-dev --no-editable --package minerva-api

FROM python:3.13-slim AS runtime
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    SYMPY_GROUND_TYPES=python
RUN groupadd --system --gid 10001 minerva \
 && useradd --system --uid 10001 --gid minerva --no-create-home --shell /usr/sbin/nologin minerva
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY services/api/alembic.ini services/api/alembic.ini
COPY services/api/alembic services/api/alembic
# Last, so a new commit does not invalidate the layers above (the layer cache stays useful).
ARG GIT_SHA=unknown
ENV MINERVA_BUILD_SHA=$GIT_SHA
USER 10001:10001
EXPOSE 8100
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8100/healthz', timeout=3).status == 200 else 1)"
# Migrations run first; the app refuses to start outside development with placeholder secrets.
# Told to stop, uvicorn waits for open requests before the app may drain its turns, and a page reading an answer is an
# open request: it is cut off after 20 s (the page then asks for the stored reply) and the answer itself goes on.
CMD ["sh", "-c", "python -m minerva_api.migrate services/api/alembic.ini && exec uvicorn minerva_api.main:app_from_env --factory --host 0.0.0.0 --port 8100 --no-server-header --no-access-log --timeout-graceful-shutdown 20"]
