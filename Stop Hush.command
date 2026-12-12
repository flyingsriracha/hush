#!/usr/bin/env bash
# Double-click to stop Hush and its engine workers (frees GPU memory).
for port in 7862 7863 7860; do
  for pid in $(lsof -ti tcp:$port -sTCP:LISTEN); do
    ps -o command= -p "$pid" | grep -qE "worker.py|uvicorn server:app" && kill "$pid" && echo "stopped :$port (pid $pid)"
  done
done
echo "Hush stopped."
