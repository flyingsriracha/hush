#!/usr/bin/env bash
# Start Hush on http://127.0.0.1:7860
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=1
exec .venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port "${VOICE_STUDIO_PORT:-7860}" "$@"
