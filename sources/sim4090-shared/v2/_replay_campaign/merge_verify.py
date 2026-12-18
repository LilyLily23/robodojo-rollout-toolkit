#!/usr/bin/env python
"""Merge verify_*.json files into one record list (later files win), then re-grade."""
import json, sys
from pathlib import Path

out = Path(sys.argv[1])
recs = {}
for p in sys.argv[2:]:
    for r in json.loads(Path(p).read_text()):
        recs[r["cell"]] = r
out.write_text(json.dumps(list(recs.values()), indent=1) + "\n")
ok = [r for r in recs.values() if r.get("gate") in ("pass", "pass_relaxed")
      and r.get("real_verdict") == "pass" and not r.get("problems")]
print(f"merged {len(recs)} records from {len(sys.argv)-2} files · publishable {len(ok)} "
      f"· withheld {len(recs)-len(ok)}")
