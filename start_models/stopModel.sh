#!/bin/bash
# Stops the running model server(s): llama-server (both builds, /workspace/llama.cpp
# and /workspace/llama.cpp-qwen4, whether started by a start script or serve.py)
# and sd-server (startFlux2Klein4B-sdserver.sh).
#
# Runs on the host or INSIDE the rocm-mi50-714v5 container: on the host it calls
# itself again in the container through docker exec.
#
#   ./stopModel.sh          stop gracefully (SIGTERM), kill after 30 s if still running
#   ./stopModel.sh --force  kill at once (SIGKILL)
#
# Afterwards it removes serve.py's run files (/workspace/run/llm-<port>.json) of
# servers that are gone, so `serve.py status` stops listing them, and shows the
# card's VRAM use.
set -uo pipefail

CONTAINER=rocm-mi50-714v5
PATTERN='/(llama-server|sd-server)( |$)'
WAIT_S=30

if [ ! -d /workspace ]; then                                  # on the host
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "Container $CONTAINER is not running: no model to stop."
    exit 0
  fi
  exec docker exec "$CONTAINER" bash /workspace/scripts/start_models/stopModel.sh "$@"
fi

SIGNAL=TERM
[ "${1:-}" = "--force" ] && SIGNAL=KILL

pids=$(pgrep -f -- "$PATTERN" || true)
if [ -z "$pids" ]; then
  echo "No model server running."
else
  echo "Stopping:"
  for p in $pids; do
    echo "  $p $(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-160)"
  done
  kill -s "$SIGNAL" $pids 2>/dev/null

  for _ in $(seq "$WAIT_S"); do
    pgrep -f -- "$PATTERN" >/dev/null || break
    sleep 1
  done
  left=$(pgrep -f -- "$PATTERN" || true)
  if [ -n "$left" ]; then
    echo "Still running after ${WAIT_S}s, killing: $left"
    kill -s KILL $left 2>/dev/null
    sleep 1
  fi
  if pgrep -f -- "$PATTERN" >/dev/null; then
    echo "ERROR: could not stop: $(pgrep -f -- "$PATTERN" | paste -sd' ')"
    exit 1
  fi
  echo "Stopped."
fi

for f in /workspace/run/llm-*.json; do                        # stale serve.py run files
  [ -e "$f" ] || continue
  pid=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("pid",""))' "$f" 2>/dev/null)
  if [ -z "$pid" ] || [ ! -d "/proc/$pid" ]; then
    rm -f "$f" && echo "Removed run file $f"
  fi
done

if command -v rocm-smi >/dev/null; then
  rocm-smi --showmeminfo vram 2>/dev/null | grep -i "vram total" || true
fi
