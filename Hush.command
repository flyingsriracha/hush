#!/usr/bin/env bash
# Double-click to start Hush (or just open it if it's already running).
cd "$(dirname "$0")/harness"
URL=http://127.0.0.1:7860
if ! curl -s -m 2 "$URL/api/status" >/dev/null; then
  echo "Starting Hush"
  mkdir -p data
  nohup ./run.sh >> data/server.log 2>&1 &
  for i in $(seq 1 60); do curl -s -m 2 "$URL/api/status" >/dev/null && break; sleep 1; done
fi
open "$URL"
echo "Hush is running at $URL (log: harness/data/server.log). You can close this window."
