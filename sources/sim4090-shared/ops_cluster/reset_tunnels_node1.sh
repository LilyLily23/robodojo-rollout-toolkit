#!/bin/bash
# Replace the old single multi-forward ssh + its curl-based supervisor with
# Lead's per-port tunnels (ops/tunnels_cluster.sh). Patterns live in this file.
set -u
pkill -9 -f "tunnel_supervisor_cluster.sh" 2>/dev/null
pkill -9 -f "ssh -N -p 41275 .*-L 7201:localhost:6021 " 2>/dev/null
sleep 1
echo "remaining ssh -N:"; ps -eo pid,args | grep "ssh -N" | grep -v grep || echo "(none)"
