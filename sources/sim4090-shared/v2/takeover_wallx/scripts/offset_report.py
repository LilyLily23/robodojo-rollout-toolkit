#!/usr/bin/env python3
"""Offset experiment pilot/full report: fold/pour x offset success table (a1-only)."""
import glob, json, sys

ROOT = "/mnt/public/hhx/Sim/v2/offset_exp/wallx"
OFFS = ["pre20", "pre10", "at", "post10"]
MAP = {(e["offset"], e["task"], e["selector"], e["layout"]): e for e in json.load(open(ROOT + "/OFFSET_MAP.json"))}


def collect():
    rows = []
    for off in OFFS:
        for b in glob.glob(ROOT + "/" + off + "/*/selector*/layout*/t*/best_of_3.json"):
            parts = b.split("/")
            task = parts[-5]
            sel = int(parts[-4].replace("selector", ""))
            lay = int(parts[-3].replace("layout", ""))
            e = MAP.get((off, task, sel, lay))
            try:
                d = json.load(open(b))
            except Exception:
                continue
            rows.append(dict(offset=off, task=task, sel=sel, lay=lay,
                             success=bool(d.get("success")), t_annot=e["t_annot"] if e else None,
                             T_steps=e["T_steps"] if e else None))
    return rows


def main():
    rows = collect()
    print("offset report (%d cells)" % len(rows))
    for task in ("fold_clothes", "pour_liquid_into_cup"):
        print("\n[%s]" % task)
        print("offset  n  succ  rate   detail")
        for off in OFFS:
            rs = [r for r in rows if r["task"] == task and r["offset"] == off]
            if not rs:
                continue
            s = sum(1 for r in rs if r["success"])
            detail = " ".join("%d_%d:%s" % (r["sel"], r["lay"], "Y" if r["success"] else "n") for r in rs)
            print("%-7s %2d %4d  %5.1f%%  %s" % (off, len(rs), s, 100.0 * s / len(rs), detail))
    json.dump(rows, open(ROOT + "/OFFSET_REPORT.json", "w"), indent=1)


if __name__ == "__main__":
    main()
