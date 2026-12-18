#!/usr/bin/env python
"""Build shards for the cells still missing after the lanes drained."""
import subprocess, sys
from pathlib import Path

camp = Path("/mnt/public/hhx/Sim/v2/_replay_campaign")
out_roots = [camp / "out/n1", camp / "out/n2"]
allcells = [l.strip() for l in (camp / "queue_all.txt").read_text().splitlines() if l.strip()]
done = set()
for o in out_roots:
    for p in o.glob("*/*/*/*/*/t*/rerender.json"):
        done.add(str(p.parent.relative_to(o)))
    for p in o.glob("*/*/*/*/*/*/t*/rerender.json"):
        done.add(str(p.parent.relative_to(o)))
missing = [c for c in allcells if c not in done]
nlanes = int(sys.argv[1]) if len(sys.argv) > 1 else 6
print(f"all {len(allcells)} done {len(done)} missing {len(missing)}")
(camp / "queue_missing.txt").write_text("\n".join(missing) + ("\n" if missing else ""))
for i in range(nlanes):
    part = missing[i::nlanes]
    (camp / f"queue_sweep{i:02d}.txt").write_text("\n".join(part) + ("\n" if part else ""))
    print(f"sweep{i:02d} {len(part)}")
