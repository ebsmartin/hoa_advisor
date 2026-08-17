# Build with `hoa bundle` first — it stages your documents and prebuilt index
# into ./deploy, which is gitignored. Nothing private is ever committed; it
# travels from your machine into the image at build time.

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOA_DOCS_ROOT=/app/documents \
    HOA_DATA_DIR=/app/data

WORKDIR /app

# Dependencies first, so edits to the app don't invalidate the install layer.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

# Config defaults; the paths above override docs_root/data_dir at runtime.
COPY config.example.toml ./config.toml

# Private material, staged by `hoa bundle`. The index makes the container
# useful immediately — no ingest, no OCR spend on the host.
COPY deploy/data /app/data
COPY deploy/documents /app/documents

# Run as a non-root user; nothing here needs to write outside /app/data.
RUN useradd --create-home --uid 10001 hoa \
    && chown -R hoa:hoa /app
USER hoa

EXPOSE 8077

# The host injects PORT. Binding to 0.0.0.0 means the app refuses to start
# unless HOA_PASSWORD or HOA_PASSWORD_HASH is set — see auth.resolve().
CMD ["sh", "-c", "hoa serve --host 0.0.0.0 --port ${PORT:-8077}"]
