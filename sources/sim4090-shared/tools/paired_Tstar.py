#!/usr/bin/env python3
"""Paired S(T)/S(0) retention scan (Lead 2026-10-30): per (source, task, selector),
pair every layout that has a T=0 result with its T>0 results, so the comparison is
same-seed (the old "selector0 S(0)=100% vs selector2 S(T)=0%" was a confound).

Output: /opt/rd_home/ops/n1_paired_Tstar.md (+ prints)
"""
import json, glob, os, collections

ROOTS = ["/mnt/public/hhx/Sim/v2/takeover",
         "/mnt/public/hhx/Sim/v2/takeover_wallx",
         "/mnt/public/hhx/Sim/v2/takeover_wallx_ab"]
OUT = "/opt/rd_home/ops/n1_paired_Tstar.md"

def scan():
    res = collections.defaultdict(dict)  # (src,task,sel) -> {(layout,T): success}
    for root in ROOTS:
        if not os.path.isdir(root): continue
        src = os.path.basename(root)
        for a1 in glob.glob(root + "/*/selector*/layout*/t*/attempt1_episode.json"):
            d = os.path.dirname(a1); task = d.split("/")[-4]; sel = d.split("/")[-3]
            lay = int(d.split("/")[-2].replace("layout", ""))
            tv = d.split("/")[-1]
            try: e = json.load(open(a1))
            except Exception: continue
            L = e.get("L"); sw = e.get("switch_step")
            t = float(sw) / L if (L and sw is not None) else float(e.get("t", 0))
            res[(src, task, sel)][(lay, round(t, 3))] = bool(e.get("success"))
    return res

def main():
    res = scan()
    md = ["# Paired S(T)/S(0) (same layout; attempt1)", "",
          "| src | task | selector | T | S(T) | paired seeds (T0=succ) | paired S(T) among T0-succ | overall S(0) |",
          "|---|---|---|---|---|---|---|---|"]
    for (src, task, sel), m in sorted(res.items()):
        ts = sorted({t for (_, t) in m})
        t0 = {lay: m[(lay, 0.0)] for (lay, t) in m if t == 0.0}
        n0 = len(t0); k0 = sum(t0.values())
        for t in ts:
            if t == 0: continue
            suc = {lay: m[(lay, t)] for (lay, tt) in m if abs(tt - t) < 1e-9}
            paired = [lay for lay in suc if lay in t0 and t0[lay]]
            kp = sum(1 for lay in paired if suc[lay])
            md.append("| %s | %s | %s | %g | %d/%d | %s | %d/%d (%.0f%%) | %d/%d |" % (
                src, task, sel, t, sum(suc.values()), len(suc),
                ",".join(map(str, sorted(paired))), kp, len(paired),
                (100.0 * kp / len(paired)) if paired else 0, k0, n0))
    text = "\n".join(md)
    open(OUT, "w").write(text + "\n")
    print(text)

if __name__ == "__main__":
    main()
