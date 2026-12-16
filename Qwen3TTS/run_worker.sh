#!/bin/sh
# Qwen3-TTS MLX worker on 127.0.0.1:7863 (QWEN3_PORT).
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false
exec ./.venv/bin/python worker.py "$@"
