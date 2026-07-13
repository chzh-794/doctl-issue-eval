# Single-stage, uv-based, non-root. Serves the Streamlit UI on 8501.
FROM python:3.11-slim

# uv for fast, reproducible installs.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Install deps from the LOCKFILE (frozen resolution → reproducible image), layer-cached before source.
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-emit-project -o requirements.txt \
    && uv pip install --system --no-cache -r requirements.txt
# Then the project itself, without re-resolving deps (already pinned above).
COPY src ./src
RUN uv pip install --system --no-cache --no-deps .

COPY app ./app
COPY data ./data
# The hosted UI reads these persisted runs. Wipe sanity/debug runs and keep only the final graded
# sweep before building, so stale artifacts don't ship in the image.
COPY runs ./runs

# Non-root.
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 8501
ENV CONCURRENCY=8
# pyarrow (used by Streamlit's tables) can segfault under its bundled mimalloc allocator on some
# builds; the system allocator is the documented fix and costs nothing for a dashboard.
ENV ARROW_DEFAULT_MEMORY_POOL=system

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
