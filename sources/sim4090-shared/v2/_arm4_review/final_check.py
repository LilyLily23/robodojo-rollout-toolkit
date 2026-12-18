#!/usr/bin/env python
"""Final delivery check for the arm4 tree. Read-only. Same output on both hosts."""
import json
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/public/hhx/Sim/delivery_20261118/data/arm4")
out = {"root": str(root), "host": subprocess.run(["hostname"], capture_output=True, text=True).stdout.strip()}

# 1. checksums (sha256 over every meta.json, as the tree has always been built)
p = subprocess.run(["sha256sum", "-c", "CHECKSUMS.sha256"], cwd=str(root),
                   capture_output=True, text=True)
ok = sum(1 for l in p.stdout.splitlines() if l.endswith(": OK"))
bad = [l for l in p.stdout.splitlines() if not l.endswith(": OK")]
out["checksums_exit"] = p.returncode
out["checksums_ok"] = ok
out["checksums_bad"] = len(bad)
out["checksums_bad_examples"] = bad[:5]

# 2. videos
mp4 = [x for x in root.rglob("*.mp4") if "_old" not in x.parts]
old = [x for x in root.rglob("_old/*.mp4")]
out["mp4_count"] = len(mp4)
out["old_count"] = len(old)
out["cells_with_old"] = len({x.parent.parent for x in old})

# 3. rerender blocks
tot = regen = 0
labels = {}
for m in root.rglob("meta.json"):
    try:
        d = json.loads(m.read_text())
    except Exception:
        out.setdefault("meta_unreadable", []).append(str(m))
        continue
    tot += 1
    r = d.get("rerender") or {}
    if r:
        regen += 1
        lab = r.get("label") or "<no-label>"
        labels[lab] = labels.get(lab, 0) + 1
out["meta_total"] = tot
out["rerender_blocks"] = regen
out["rerender_labels"] = labels

# 4. ledgers
for name in ("RERENDER.tsv", "REAL_VERDICT.tsv", "MANIFEST.tsv"):
    f = root / name
    out[name + "_rows"] = (len(f.read_text().splitlines()) - 1) if f.is_file() else None
if (root / "RERENDER.tsv").is_file():
    head = (root / "RERENDER.tsv").read_text().splitlines()[0].split("\t")
    gi = head.index("gate")
    gates = {}
    for l in (root / "RERENDER.tsv").read_text().splitlines()[1:]:
        if l.strip():
            g = l.split("\t")[gi]
            gates[g] = gates.get(g, 0) + 1
    out["RERENDER_gates"] = gates
if (root / "REAL_VERDICT.tsv").is_file():
    lines = (root / "REAL_VERDICT.tsv").read_text().splitlines()
    head = lines[0].split("\t")
    vi = head.index("real_verdict")
    og = head.index("old_gate")
    v, o = {}, {}
    for l in lines[1:]:
        if not l.strip():
            continue
        f = l.split("\t")
        v[f[vi]] = v.get(f[vi], 0) + 1
        o[f[og]] = o.get(f[og], 0) + 1
    out["REAL_VERDICT_verdicts"] = v
    out["REAL_VERDICT_old_gate"] = o

print(json.dumps(out, indent=1, sort_keys=True))
