#!/usr/bin/env python3
"""Per-seed offset matrix: each rollout x 4 offsets success (Y/n), a1-only."""
import glob, json, sys

ROOT = "/mnt/public/hhx/Sim/v2/offset_exp/wallx"
OFFS = ["pre20", "pre10", "at", "post10"]
MAP = {(e["offset"], e["task"], e["selector"], e["layout"]): e for e in json.load(open(ROOT + "/OFFSET_MAP.json"))}


def collect():
    res = {}
    for off in OFFS:
        for b in glob.glob(ROOT + "/" + off + "/*/selector*/layout*/t*/best_of_3.json"):
            p = b.split("/")
            task, sel, lay = p[-5], int(p[-4].replace("selector", "")), int(p[-3].replace("layout", ""))
            try:
                d = json.load(open(b))
            except Exception:
                continue
            res.setdefault((task, sel, lay), {})[off] = (bool(d.get("success")), MAP.get((off, task, sel, lay), {}).get("t_annot"))
    return res


def main():
    res = collect()
    for task in ("fold_clothes", "pour_liquid_into_cup"):
        rows = [(k, v) for k, v in sorted(res.items()) if k[0] == task]
        if not rows:
            continue
        print("\n[%s] per-seed matrix (Y=success, .=not run)" % task)
        print("seed          t*annot   pre20 pre10   at  post10   #succ")
        agg = {o: [0, 0] for o in OFFS}
        for (tk, sel, lay), v in rows:
            annot = next((v[o][1] for o in OFFS if o in v and v[o][1] is not None), None)
            cells = []
            succ = 0
            for o in OFFS:
                if o in v:
                    agg[o][1] += 1
                    if v[o][0]:
                        cells.append("Y"); succ += 1; agg[o][0] += 1
                    else:
                        cells.append("n")
                else:
                    cells.append(".")
            print("%d_%-3d       %-6s   %s   %d/4" % (sel, lay, ("" if annot is None else str(annot)), "    ".join(cells), succ))
        print("SUCCESS RATE:")
        for o in OFFS:
            n = agg[o][1]
            print("  %-6s %2d/%-2d = %s" % (o, agg[o][0], n, ("%.0f%%" % (100.0 * agg[o][0] / n)) if n else "n/a"))
    json.dump({("%s_%d_%d" % k): {o: v[o][0] for o in v} for k, v in res.items()},
              open(ROOT + "/OFFSET_MATRIX.json", "w"), indent=1)


if __name__ == "__main__":
    main()
