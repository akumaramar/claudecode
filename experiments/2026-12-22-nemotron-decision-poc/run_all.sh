#!/usr/bin/env bash
# usage: run_all.sh LLAMA_SERVER MODEL_DIR   (one model at a time, so timings do not interfere)
set -u
cd "$(dirname "$0")"; mkdir -p results
for m in nemotron ministral; do
  kind=decision; [ $m = ministral ] && kind=generative
  "$1" -m "$2/$m.gguf" --host 127.0.0.1 --port 8099 -t 4 -c 4096 -b 4096 -ub 4096 --parallel 1 >"$2/$m.log" 2>&1 & P=$!
  trap 'kill $P 2>/dev/null' EXIT
  for i in $(seq 120); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; sleep 1; done
  python3 run.py $kind guard http://127.0.0.1:8099 $m
  python3 run.py $kind shortlist http://127.0.0.1:8099 $m
  python3 run.py $kind shortlist_reversed http://127.0.0.1:8099 $m
  python3 run.py $kind banking http://127.0.0.1:8099 $m 8
  kill $P; wait $P 2>/dev/null
done
echo finished
