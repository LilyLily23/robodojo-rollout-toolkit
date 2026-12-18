#!/bin/bash
# restart_watchdog_local.sh -- (re)start the local hang watchdog, exactly one
# instance. Kill logic lives here (not inline in a shell command) so that the
# pattern can never match the caller's own command line.
set -uo pipefail
W=/media/star/Work/Sim/timing_value_rd/ops/hang_watchdog_local.sh
for pid in $(ps -eo pid,args | grep -F "hang_watchdog_local.sh" | grep -v "grep" | grep -v "bash -c" | awk '{print $1}'); do
  [ "$pid" = "$$" ] && continue
  kill -9 "$pid" 2>/dev/null && echo "stopped old watchdog pid=$pid"
done
# also the unified script directly (exec'd child has bash <.../hang_watchdog.sh> in argv)
for pid in $(ps -eo pid,args | grep -F "ops/hang_watchdog.sh" | grep -v "grep" | awk '{print $1}'); do
  [ "$pid" = "$$" ] && continue
  kill -9 "$pid" 2>/dev/null && echo "stopped old unified watchdog pid=$pid"
done
sleep 1
setsid nohup bash "$W" 300 > /tmp/rd_hang_watchdog.out 2>&1 < /dev/null &
sleep 2
ps -eo pid,args | grep -F "hang_watchdog" | grep -v "grep" | grep -v "bash -c" | head -3
