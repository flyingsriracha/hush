#!/bin/sh
# DramaBox MPS worker on 127.0.0.1:7862. Set DRAMABOX_WATERMARK=0 to disable Perth watermarking.
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export TOKENIZERS_PARALLELISM=false
exec ./.venv/bin/python worker.py "$@"
