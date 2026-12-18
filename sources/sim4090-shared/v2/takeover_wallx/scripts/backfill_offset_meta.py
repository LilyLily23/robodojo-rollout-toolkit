#!/usr/bin/env python3
"""Backfill offset-experiment fields (exp/offset/t_annot/T_steps_abs) into attempt/b3 jsons."""
import glob, json, os

MAP = json.load(open("/mnt/public/hhx/Sim/v2/offset_exp/wallx/OFFSET_MAP.json"))
IDX = {}
for e in MAP:
    IDX[(e["offset"], e["task"], e["selector"], e["layout"])] = e

ROOT = "/mnt/public/hhx/Sim/v2/offset_exp/wallx"
n = 0
for off in ("pre20", "pre10", "at", "post10"):
    for cell in glob.glob(os.path.join(ROOT, off, "*", "selector*", "layout*", "t*")):
        parts = cell.split("/")
        task, sel_s, lay_s = parts[-4], parts[-3], parts[-2]
        sel, lay = int(sel_s.replace("selector", "")), int(lay_s.replace("layout", ""))
        e = IDX.get((off, task, sel, lay))
        if not e:
            continue
        prov = {"exp": "offset", "offset": off, "t_annot": e["t_annot"],
                "T_steps_abs": e["T_steps"], "arm4_offset": bool(e.get("t"))}
        for f in glob.glob(cell + "/attempt*_episode.json") + glob.glob(cell + "/best_of_3.json"):
            try:
                d = json.load(open(f))
            except Exception:
                continue
            changed = False
            for k, v in prov.items():
                if d.get(k) != v:
                    d[k] = v
                    changed = True
            if changed:
                json.dump(d, open(f, "w"), indent=2)
                n += 1
print("offset meta backfilled files:", n)


if __name__ == "__main__":
    pass
