#!/bin/bash
# Trim stale Kit crash artifacts in the SHARED install dir (written by BOTH nodes).
# ROOT CAUSE (node1, 2026-10-28): with 1100+ crash_*.txt / 150 *.py.txt / *.dmp accumulated
# there, every fresh Isaac startup SIGSEGVs during env build (random sites: libusd_hdSt,
# libOpenEXR, cuRobo/warp). Purging that dir made env build pass (verified 23:07).
# Keeps newest 20 reports for diagnosis; never touches farm/takeover production data.
set -uo pipefail
K=/mnt/public/cwy/robodojo-x1pro/env/lib/python3.11/site-packages/isaacsim/kit
[ -d "$K/data/Kit/Isaac-Sim/5.1" ] || exit 0
python3 - "$K" <<'PY'
import glob, os, sys
K = sys.argv[1]
D = os.path.join(K, "data", "Kit", "Isaac-Sim", "5.1")
def trim(pattern, keep):
    fs = glob.glob(os.path.join(D, pattern))
    fs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    for f in fs[keep:]:
        try: os.remove(f)
        except OSError: pass
trim("crash_*.txt", 20)
trim("*.py.txt", 20)
for pat in ("*.dmp", "*.dmp.toml"):
    for f in glob.glob(os.path.join(D, pat)):
        try: os.remove(f)
        except OSError: pass
for app in ("Isaac-Sim", "Isaac-Sim Python"):
    L = os.path.join(K, "logs", "Kit", app, "5.1")
    if not os.path.isdir(L):
        continue
    fs = glob.glob(os.path.join(L, "kit_*.log"))
    fs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    for f in fs[10:]:
        try: os.remove(f)
        except OSError: pass
PY
exit 0
