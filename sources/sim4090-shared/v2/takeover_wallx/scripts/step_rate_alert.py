#!/usr/bin/env python3
"""Alert when an active WallX worker step rate is >3x slower than the median (slow-but-alive detection).
Appends alerts to /tmp/wallx_slow_workers.log, dedup per log for 10 minutes.
"""
import glob, os, re, statistics, time

LOGD = "/mnt/public/hhx/Sim/v2/takeover_wallx/logs"
ALERT = "/tmp/wallx_slow_workers.log"
PAT = re.compile(r"\[wallx_tko\] step=(\d+) elapsed=(\d+)s")
last = {}
if os.path.exists(ALERT):
    for line in open(ALERT):
        parts = line.split()
        if len(parts) >= 2:
            last[parts[1]] = line

rates = {}
for f in glob.glob(LOGD + "/dagger_*.log"):
    if time.time() - os.path.getmtime(f) > 300:
        continue
    try:
        tail = open(f, "rb").read()[-400000:].decode("utf-8", "ignore")
    except Exception:
        continue
    ms = PAT.findall(tail)
    if not ms:
        continue
    step, el = int(ms[-1][0]), int(ms[-1][1])
    if el < 20 or step < 20:
        continue
    rates[os.path.basename(f)] = step / float(el)

if len(rates) >= 2:
    med = statistics.median(rates.values())
    for name, r in rates.items():
        if med > 0 and r < med / 3.0:
            line = "%.0f %s rate=%.2f steps/s median=%.2f steps/s (%.1fx slower)" % (
                time.time(), name, r, med, med / max(r, 1e-9))
            prev = last.get(name)
            if prev is None or (time.time() - float(prev.split()[0])) > 600:
                with open(ALERT, "a") as f:
                    f.write(line + "\n")
                print("[alert]", line, flush=True)
