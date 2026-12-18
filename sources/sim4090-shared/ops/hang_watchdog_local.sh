#!/bin/bash
# compatibility wrapper: the unified watchdog now auto-detects log files via
# /proc/<pid>/fd/1 and therefore works for both single-cell and batch mode.
exec bash /media/star/Work/Sim/timing_value_rd/ops/hang_watchdog.sh "${1:-300}"
