#!/usr/bin/env bash
# Double-click to stop Hush and its engine workers (frees GPU memory).
# The server goes first so it cannot restart a worker; we wait for each port we signalled to close.
stop() {  # stop our listeners on the given ports, then wait up to 30 s for those ports to close
  local port pid killed=() busy
  for port in "$@"; do
    for pid in $(lsof -ti tcp:$port -sTCP:LISTEN); do
      ps -o command= -p "$pid" | grep -qE "worker.py|uvicorn server:app" && kill "$pid" && echo "stopping :$port (pid $pid)" && killed+=("$port")
    done
  done
  for i in $(seq 1 30); do
    busy=""
    for port in "${killed[@]}"; do lsof -ti tcp:$port -sTCP:LISTEN >/dev/null && busy="$busy :$port"; done
    [ -z "$busy" ] && return 0
    sleep 1
  done
  echo "Still busy after 30 s:$busy"
  failed=1
}
stop 7860
stop 7863 7862
[ -n "$failed" ] && exit 1
echo "Hush stopped."
