#!/usr/bin/env python3
"""T* scanner: per task, attempt1 success rate vs takeover point T; T* = the LATEST
T whose expert success rate is >= 80% (with n >= MIN_N). T* is the task's
"recoverable-window boundary" (Lead 2026-10-30 spec).

Scans v2/takeover* trees (n1 VPP2 line + wallx lines, tagged by source).
Output: markdown table + JSON to /opt/rd_home/ops/n1_Tstar_latest.{md,json}

NOTE: T here is the nominal switch fraction (switch_step / L). Cells whose
episode json says clamped=true had switch_step clamped to the prefix length, so
the EFFECTIVE T is switch_step/L - reported as T_eff and used for the curve when
it differs from nominal.
"""
import json, glob, os, collections, sys

ROOTS = ["/mnt/public/hhx/Sim/v2/takeover",
         "/mnt/public/hhx/Sim/v2/takeover_wallx",
         "/mnt/public/hhx/Sim/v2/takeover_wallx_ab"]
TS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8]
MIN_N = 3
GOOD = 0.8
OUT_MD = "/opt/rd_home/ops/n1_Tstar_latest.md"
OUT_JSON = "/opt/rd_home/ops/n1_Tstar_latest.json"

def scan():
    rows = []
    for root in ROOTS:
        if not os.path.isdir(root): continue
        src = os.path.basename(root)
        for a1 in glob.glob(root + "/*/selector*/layout*/t*/attempt1_episode.json"):
            d = os.path.dirname(a1)
            task = d.split("/")[-4]
            try: e = json.load(open(a1))
            except Exception: continue
            L = e.get("L")
            sw = e.get("switch_step")
            nominal = round(float(e.get("t", 0.0)), 3)
            eff = round(float(sw) / L, 3) if (L and sw is not None) else nominal
            rows.append(dict(src=src, task=task, t_nom=nominal, t_eff=eff,
                             success=bool(e.get("success")), steps=e.get("steps"),
                             clamped=bool(e.get("clamped")), cell=d.replace(root + "/", "")))
    return rows

def table(rows):
    keys = sorted({(r["src"], r["task"]) for r in rows})
    out = []
    for src, task in keys:
        sub = [r for r in rows if r["src"] == src and r["task"] == task]
        cells = []
        for tv in TS:
            s = [r for r in sub if abs(r["t_eff"] - tv) < 1e-9]
            n = len(s); k = sum(1 for r in s if r["success"])
            cells.append(f"{k}/{n}" if n else "—")
        # T*: latest T (sorted desc) with rate >= GOOD and n >= MIN_N
        tstar = None
        for tv in sorted([t for t in TS if t > 0], reverse=True):
            s = [r for r in sub if abs(r["t_eff"] - tv) < 1e-9]
            if len(s) >= MIN_N and sum(1 for r in s if r["success"]) / len(s) >= GOOD:
                tstar = tv; break
        out.append((src, task, cells, tstar, len(sub)))
    return out

def main():
    rows = scan()
    tab = table(rows)
    md = ["# T* scan (attempt1 success vs takeover point T; T*=latest T with >=80%% and n>=%d)" % MIN_N, "",
          "| source | task | " + " | ".join("T=%g" % t for t in TS) + " | T* | n |",
          "|---|---|" + "---|" * (len(TS) + 2)]
    for src, task, cells, tstar, n in tab:
        md.append("| %s | %s | %s | %s | %d |" % (src, task, " | ".join(cells),
                                                  ("%g" % tstar) if tstar is not None else "?", n))
    md += ["", "T_eff is used (clamped cells recorded at their true switch fraction).", ""]
    # failure detail for T>0
    md += ["## T>0 cells (attempt1)", "", "| cell | T_eff | success | steps | clamped |", "|---|---|---|---|---|"]
    for r in sorted([r for r in rows if r["t_eff"] > 0], key=lambda r: (r["src"], r["task"], r["t_eff"], r["cell"])):
        md.append("| %s/%s | %g | %s | %s | %s |" % (r["src"], r["cell"], r["t_eff"], r["success"], r["steps"], r["clamped"]))
    text = "\n".join(md)
    open(OUT_MD, "w").write(text + "\n")
    json.dump([dict(src=s, task=t, tstar=ts, n=n,
                    rates={("%g" % tv): sum(1 for r in rows if r["src"] == s and r["task"] == t and abs(r["t_eff"] - tv) < 1e-9 and r["success"]) /
                           max(1, sum(1 for r in rows if r["src"] == s and r["task"] == t and abs(r["t_eff"] - tv) < 1e-9))
                           for tv in TS})
               for s, t, _, ts, n in tab], open(OUT_JSON, "w"), indent=1)
    print(text)
    return 0

if __name__ == "__main__":
    sys.exit(main())
