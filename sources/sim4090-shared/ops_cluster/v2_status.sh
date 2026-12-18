#!/bin/bash
# v2 status: per-task success/total from v2 tree, media/disk usage, tunnel health.
set -uo pipefail
ROOT=/mnt/public/hhx/Sim
LOG=/opt/rd_home/logs/v2_status.log
mkdir -p /opt/rd_home/logs
snap(){
  echo "=== $(date '+%F %T') ==="
  python3 - <<'PY'
import glob,json,os,collections
root='/mnt/public/hhx/Sim/v2/takeover'
c=collections.Counter(); s=collections.Counter()
for f in glob.glob(root+'/**/best_of_3.json',recursive=True):
    try: j=json.load(open(f))
    except: continue
    k=j.get('task'); c[k]+=1; s[k]+=1 if j.get('success') else 0
for k in sorted(set(list(c)+['fold_clothes','pour_liquid_into_cup','make_kong','build_tower'])):
    print("  %-22s success=%d total=%d"%(k,s[k],c[k]))
PY
  echo "  media_used=$(du -sh /opt/rd_media 2>/dev/null | cut -f1) disk_/=$(df -h / | tail -1 | awk '{print $4}') free yrfs=$(df -h /mnt/public | tail -1 | awk '{print $4}')"
  echo "  tunnels: $(for p in 7230 7231 7232 7233 7234 7235 7236 7237; do printf "%s=%s " $p "$(curl -s -o /dev/null -w "%{http_code}" --max-time 3 http://127.0.0.1:$p/)"; done)"
  echo "  workers=$(ps -eo args | grep -c "[t]akeover_rollout.py.*v2")"
}
if [ "${1:-}" = "--once" ]; then snap; exit 0; fi
while true; do snap >> "$LOG"; sleep 1800; done
