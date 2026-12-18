#!/bin/bash
# Launch the cluster production line: one Isaac worker per node.
# node1: stack_blocks takeover (7201->6021), node2: insert_tubes (7202->6022).
N=$1  # 1 or 2
cd /mnt/public/hhx/Sim || exit 1
if [ "$N" = 1 ]; then
  exec bash w_env.sh 3 bash -c "RD_ROOT_DATA=/mnt/public/hhx/Sim PYTHON=/mnt/public/cwy/robodojo-x1pro/env/bin/python bash /mnt/public/hhx/Sim/run_tcurve.sh stack_blocks 7201 /mnt/public/hhx/Sim"
else
  exec bash w_env.sh 3 bash -c "RD_ROOT_DATA=/mnt/public/hhx/Sim PYTHON=/mnt/public/cwy/robodojo-x1pro/env/bin/python bash /mnt/public/hhx/Sim/run_tcurve.sh insert_tubes 7202 /mnt/public/hhx/Sim"
fi
