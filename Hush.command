#!/usr/bin/env bash
# Double-click to start Hush (or just open it if it's already running).
cd "$(dirname "$0")/harness"
URL=http://127.0.0.1:7860
# [.] keeps the pattern from matching a shell that merely contains it; the port skips scratch servers on other ports.
if pgrep -f "uvicorn server[:]app --host 127[.]0[.]0[.]1 --port 7860( |$)" >/dev/null; then
  echo "Hush is already running or starting"
else
  echo "Starting Hush"
  mkdir -p data
  nohup ./run.sh >> data/server.log 2>&1 &
fi
for i in $(seq 1 60); do curl -sf -m 2 "$URL/api/status" >/dev/null && ready=1 && break; sleep 1; done
if [ -z "$ready" ]; then
  echo "Error: Hush did not answer at $URL within 60 s. See harness/data/server.log."
  exit 1
fi
open "$URL"
echo "Hush is running at $URL (log: harness/data/server.log). You can close this window."
