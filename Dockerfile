# syntax=docker/dockerfile:1.7
# Multi-arch (linux/amd64, linux/arm64) Campfire Companion Sidecar image
# Opt-in Phase 7 BYOK AI agent engine (Apache-2.0). Runs strictly non-root with read-only rootfs.

FROM ghcr.io/astral-sh/uv:0.13 AS uv_bin

FROM python:3.12-slim-trixie AS runtime

COPY --from=uv_bin /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:${PATH}"

WORKDIR /app

# Create unprivileged runtime user and persistent encrypted-data directory.
# Keep /app owned by root:root (0755/0644); only /data is owned by companion:companion.
RUN groupadd --system --gid 10002 companion \
    && useradd --system --uid 10002 --gid companion --home-dir /app --shell /usr/sbin/nologin companion \
    && mkdir -p /data \
    && chown companion:companion /data \
    && chmod 0700 /data

COPY --chown=root:root pyproject.toml uv.lock* README.md LICENSE ./
COPY --chown=root:root src ./src

# Note: when building from the workspace root, campfire-sdk can be installed alongside.
# In standalone builds, campfire-sdk is resolved from the configured package index.
RUN uv venv /app/.venv \
    && uv pip install --python /app/.venv/bin/python --no-cache . \
    && chown -R root:root /app \
    && chmod -R u=rwX,go=rX /app

USER companion

CMD ["campfire-companion", "run"]
