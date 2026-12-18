#!/usr/bin/env bash
# finalize_delivery.sh -- 收工流程：停本地 worker -> 刷新审计 -> 出最终曲线/HTML -> 打印统计
# 只操作本地 desktop（集群 node1/node2 由各自 freeze 脚本负责）。
# 用法：
#   bash ops/finalize_delivery.sh --stop          # 停本地 worker（生产结束后）
#   bash ops/finalize_delivery.sh --refresh       # 只刷新审计 + 重建 HTML 报告
#   bash ops/finalize_delivery.sh --all           # stop + refresh + final stats
set -uo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$HOME/miniconda3/envs/RoboDojo/bin/python"
DO_STOP=0; DO_REFRESH=0
for a in "$@"; do
  case "$a" in
    --stop) DO_STOP=1 ;;
    --refresh) DO_REFRESH=1 ;;
    --all) DO_STOP=1; DO_REFRESH=1 ;;
    *) echo "unknown arg: $a"; exit 2 ;;
  esac
done

if [ "$DO_STOP" = 1 ]; then
  echo "[finalize] stopping local takeover workers (freeze_local + kill_local_all)"
  bash "$PROJ/ops/freeze_local.sh" 2>&1 | tail -3 || true
  bash "$PROJ/ops/kill_local_all.sh" 2>&1 | tail -5 || true
  sleep 3
  ps -eo args | grep -E "[w]_tk_local|[r]un_tcurve|takeover_rollout" | head -5 || true
fi

if [ "$DO_REFRESH" = 1 ]; then
  echo "[finalize] audit refresh (single pass: mirror + scan + merged tcurve)"
  bash "$PROJ/audit/refresh.sh" 2>&1 | tail -25 || echo "[finalize] refresh failed (keep last mirror)"
  echo "[finalize] rebuild rollout HTML report"
  ( cd "$PROJ" && "$PY" build_rollout_report.py 2>&1 | tail -3 ) || echo "[finalize] report build failed"
fi

echo "[finalize] final stats"
"$PY" - "$PROJ" <<'PY'
import csv, glob, json, os, sys
from collections import defaultdict
proj = sys.argv[1]
rows = list(csv.DictReader(open(os.path.join(proj, "audit", "merged_tcurve.csv"))))
iso = [r for r in rows if r["pipeline"] == "isolated" and r["trust"].startswith("trusted") and r["status"] == "ok"]
by_t = defaultdict(lambda: [0, 0]); by_task = defaultdict(lambda: [0, 0])
for r in iso:
    s = 1 if r["success"] == "True" else 0
    by_t[r["t"]][0] += s; by_t[r["t"]][1] += 1
    by_task[r["task"]][0] += s; by_task[r["task"]][1] += 1
    # dynamic: local tree + mirror
total = len(iso); succ = sum(1 for r in iso if r["success"] == "True")
print(f"  isolated trusted cells: {total}  success: {succ} ({100*succ/max(1,total):.1f}%)")
for t in ["0.0", "0.15", "0.3", "0.5", "0.7", "0.9"]:
    s, n = by_t.get(t, [0, 0]); print(f"    T={t}: {s}/{n} = {100*s/max(1,n):.1f}%")
for k, (s, n) in sorted(by_task.items()): print(f"    {k}: {s}/{n} = {100*s/max(1,n):.1f}%")
# volumes
for tree in ("takeover", "audit/cluster_mirror/takeover"):
    p = os.path.join(proj, tree)
    if os.path.isdir(p):
        n_files = sum(len(f) for _, _, f in os.walk(p)); sz = 0
        for root, _, files in os.walk(p):
            for f in files:
                try: sz += os.path.getsize(os.path.join(root, f))
                except OSError: pass
        print(f"  {tree}: {n_files} files, {sz/1e9:.2f} GB")
json.dump({"isolated_cells": total, "success": succ,
           "by_t": {t: by_t.get(t, [0, 0]) for t in ["0.0","0.15","0.3","0.5","0.7","0.9"]},
           "by_task": {k: list(v) for k, v in by_task.items()}},
          open(os.path.join(proj, "audit", "final_stats.json"), "w"), indent=2)
print("  -> audit/final_stats.json")
PY
echo "[finalize] done. 下一步：唤醒 s4-data-prep 重建 6 臂数据集并同步 A100；a100-ops 做最后 raw 增量。"
