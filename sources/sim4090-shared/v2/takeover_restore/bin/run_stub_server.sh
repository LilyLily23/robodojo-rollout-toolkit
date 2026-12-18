#!/bin/bash
# run_stub_server.sh <port> -- protocol-compatible stub for physics canaries.
# NOTE: websockets>=13 is installed into .../takeover_restore/pylibs and put on
# PYTHONPATH *here only*. The Isaac sim process keeps the env's websockets 12.0
# (isaacsim-kernel pins ==12.0), so this must never leak into run_restore.sh.
set -uo pipefail
PORT=${1:?port}
ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
BASE=/mnt/public/cwy/robodojo-x1pro
RST=/mnt/public/hhx/Sim/v2/takeover_restore
export PYTHONPATH=$RST/pylibs:$ROOT:$ROOT/XPolicyLab:$RST/bin
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
exec "$BASE/env/bin/python" -u "$RST/bin/stub_policy_server.py" --host 127.0.0.1 --port "$PORT"
