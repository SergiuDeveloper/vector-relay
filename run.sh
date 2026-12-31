#!/bin/sh
# Start VectorRelay on http://127.0.0.1:${VECTOR_RELAY_PORT:-8600}
cd "$(dirname "$0")"
exec uv run uvicorn --app-dir server app:app --host "${VECTOR_RELAY_HOST:-127.0.0.1}" --port "${VECTOR_RELAY_PORT:-8600}"
