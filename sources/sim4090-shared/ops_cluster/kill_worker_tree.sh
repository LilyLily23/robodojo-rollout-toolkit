#!/bin/bash
# Kill ONE tk worker tree and (optionally) its escaped orphans.
# usage: kill_worker_tree.sh <root_pid> [port]
# Batch-aware: batch-mode takeover_rollout has --cells-file instead of --layout on the
# cmdline, so orphans are matched by "--server <port>" AND/OR RD_CLUSTER_HOME=_p<port>.
set -uo pipefail
ROOT=${1:?usage: kill_worker_tree.sh <root_pid> [port]}
PORT=${2:-}
collect(){ local p=$1; echo "$p"; for c in $(ps -eo pid,ppid | awk -v pp="$p" '$2==pp{print $1}'); do collect "$c"; done; }
PIDS=$(collect "$ROOT" | tr '\n' ' ')
echo "tree root=$ROOT pids: $PIDS"
for p in $PIDS; do kill -TERM "$p" 2>/dev/null; done
sleep 5
for p in $PIDS; do kill -0 "$p" 2>/dev/null && { echo "KILL $p"; kill -KILL "$p" 2>/dev/null; }; done
sleep 1
if [ -n "$PORT" ]; then
  echo "orphan sweep port=$PORT (PPID=1, single+batch aware)"
  for p in $(ps -eo pid,ppid,args | awk '$2==1{print $1}'); do
    cmd=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null || true)
    case "$cmd" in *takeover_rollout.py*) ;; *) continue ;; esac
    envs=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null || true)
    match=0
    case "$cmd" in *"--server ${PORT} "*) match=1 ;; esac
    if [ "$match" = "0" ]; then echo "$envs" | grep -q "_p${PORT}$" && match=1 || true; fi
    if [ "$match" = "1" ]; then
      PG=$(ps -o pgid= -p "$p" 2>/dev/null | tr -d ' ')
      echo "orphan KILL pid=$p pgid=${PG:-?}"
      [ -n "${PG:-}" ] && kill -KILL -"$PG" 2>/dev/null
    fi
  done
fi
sleep 1
for p in $PIDS; do kill -0 "$p" 2>/dev/null && echo "STILL ALIVE $p"; done
echo "done root=$ROOT"
