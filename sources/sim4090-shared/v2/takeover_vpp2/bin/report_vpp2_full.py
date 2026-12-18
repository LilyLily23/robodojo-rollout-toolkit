#!/usr/bin/env python3
"""Full progress / failure report for the VPP2 make_kong takeover route.

Reads out/vpp2/**/best_of_3.json plus per-attempt episode JSONs, splits the
cells into early-T (near-reset) and late-T (the regime that actually matters),
and classifies every all-3-attempt failure as restore-fail vs policy-fail.

Usage: report_vpp2_full.py [--show-cells]
"""
import json
import os
import glob
import datetime
import sys
import re

OUT = "/mnt/public/hhx/Sim/v2/takeover_4090/out/vpp2"
CELLS = "/mnt/public/hhx/Sim/v2/takeover_vpp2/cells/vpp2_all.txt"
EARLY_T_MAX = 0.07          # 9 early cells are t=0.0367/0.0567; 39 late are >=0.2467
TOTAL = 48


def load_expected():
    exp = []
    with open(CELLS) as f:
        for line in f:
            p = line.split()
            if len(p) < 6:
                continue
            sel, lay, t, e = int(p[0]), int(p[1]), float(p[2]), int(float(p[5]))
            exp.append(dict(selector=sel, layout=lay, t=t, e_frame=e, budget=e + 600))
    return exp


def cell_key(d):
    return (int(d["selector"]), int(d["layout"]), round(float(d["t"]), 6))


def classify(cell_dir, b3):
    """Return (verdict, detail) for a finished cell."""
    outcomes = b3.get("attempt_outcomes") or []
    statuses = [str(a.get("status", "done")) for a in outcomes]
    restore_bad = any(s == "restore_failed" for s in statuses)
    if b3.get("success"):
        return "SUCCESS", ""
    if restore_bad:
        return "RESTORE_FAIL", "status=restore_failed"
    # inspect the episode JSONs: a clean restore means the policy genuinely failed
    worst = None
    details = []
    for a in outcomes:
        n = a.get("attempt")
        p = os.path.join(cell_dir, "attempt%s_episode.json" % n)
        if not os.path.exists(p):
            details.append("attempt%s: no episode json" % n)
            continue
        try:
            ep = json.load(open(p))
        except Exception as exc:  # noqa: BLE001
            details.append("attempt%s: unreadable (%s)" % (n, exc))
            continue
        rr = ep.get("restore_report") or {}
        errs = []
        for typ, v in (rr.get("types") or {}).items():
            if typ == "rigid":
                if v.get("restored", 0) != v.get("n", 0):
                    errs.append("rigid %s/%s" % (v.get("restored"), v.get("n")))
                if (v.get("max_pos_err_m") or 0) > 1e-4:
                    errs.append("rigid max_pos_err=%.2g" % v["max_pos_err_m"])
            elif typ == "robot":
                for jn, jv in v.items():
                    if abs(jv.get("arm_err_rad") or 0) > 1e-4:
                        errs.append("%s err=%.2g" % (jn, jv["arm_err_rad"]))
            elif typ == "appearance":
                continue
        if rr.get("failed"):
            errs.append("failed=%s" % (rr["failed"],))
        if errs:
            details.append("attempt%s restore issues: %s" % (n, ", ".join(errs)))
            worst = "RESTORE_ISSUE"
        else:
            details.append("attempt%s restore clean, policy %s" %
                           (n, "success" if ep.get("success") else "failed"))
    if worst:
        return worst, "; ".join(details)
    return "POLICY_FAIL", "; ".join(details)


def main():
    show = "--show-cells" in sys.argv
    exp = load_expected()
    done = {}
    for f in glob.glob(os.path.join(OUT, "**", "best_of_3.json"), recursive=True):
        try:
            d = json.load(open(f))
        except Exception:  # noqa: BLE001
            continue
        d["_mtime"] = os.path.getmtime(f)
        d["_dir"] = os.path.dirname(f)
        done[cell_key(d)] = d

    rows = []
    for e in exp:
        k = (e["selector"], e["layout"], round(e["t"], 6))
        d = done.get(k)
        if d is None:
            rows.append(dict(exp=e, done=False))
            continue
        verdict, detail = classify(d["_dir"], d)
        rows.append(dict(exp=e, done=True, d=d, verdict=verdict, detail=detail))

    def is_early(e):
        return e["t"] <= EARLY_T_MAX

    for name, sel in (("EARLY-T (near-reset)", True), ("LATE-T (the real test)", False)):
        rs = [r for r in rows if is_early(r["exp"]) == sel]
        dn = [r for r in rs if r["done"]]
        ok = [r for r in dn if r["verdict"] == "SUCCESS"]
        print("%-24s %2d/%2d done  success %2d  rate %s" %
              (name, len(dn), len(rs), len(ok),
               ("%.0f%%" % (100.0 * len(ok) / len(dn))) if dn else "n/a"))
        for r in dn:
            if r["verdict"] != "SUCCESS":
                print("    FAIL %s t=%.4f attempts=%s  %s -- %s" %
                      ("s%d/l%d" % (r["exp"]["selector"], r["exp"]["layout"]),
                       r["exp"]["t"], r["d"].get("attempts"), r["verdict"], r["detail"]))

    dn = [r for r in rows if r["done"]]
    ok = [r for r in dn if r["verdict"] == "SUCCESS"]
    print("\nTOTAL %d/%d done  success %d  fail %d  rate %s" %
          (len(dn), TOTAL, len(ok), len(dn) - len(ok),
           ("%.1f%%" % (100.0 * len(ok) / len(dn))) if dn else "n/a"))

    # attempt-level stats for late cells
    late_done = [r for r in dn if not is_early(r["exp"])]
    late_att = sum(int(r["d"].get("attempts") or 0) for r in late_done)
    print("late-T attempt1 success rate: %d/%d cells" %
          (sum(1 for r in late_done if int(r["d"].get("attempts") or 0) == 1 and
               r["verdict"] == "SUCCESS"), len(late_done)))

    # time / pace
    if len(dn) >= 2:
        t0 = min(r["d"]["_mtime"] for r in dn)
        t1 = max(r["d"]["_mtime"] for r in dn)
        span = max(t1 - t0, 1e-9) / 3600.0
        print("span %.2f h  cells/h %.2f  (first %s last %s)" %
              (span, len(dn) / span,
               datetime.datetime.fromtimestamp(t0).strftime("%H:%M:%S"),
               datetime.datetime.fromtimestamp(t1).strftime("%H:%M:%S")))

    # remaining work + ETA scenarios at a given rate
    rate = 1.87
    for tag, mult in (("all attempt1", 1), ("50% late need 3", None), ("all late need 3", 3)):
        rem = 0
        for r in rows:
            if r["done"]:
                continue
            base = r["exp"]["budget"]
            if mult is None:
                rem += base if is_early(r["exp"]) else base * 2.0
            elif is_early(r["exp"]):
                rem += base
            else:
                rem += base * mult
        hrs = rem / rate / 3600.0
        print("ETA %-16s %6d steps = %5.1f h -> %s" %
              (tag, rem, hrs,
               (datetime.datetime.now() + datetime.timedelta(hours=hrs)).strftime("%m-%d %H:%M")))

    claims = glob.glob(os.path.join(OUT, "**", ".claim"), recursive=True)
    print("\nin flight (%d):" % len(claims))
    for c in sorted(claims):
        info = ""
        try:
            info = open(os.path.join(c, "info")).read().strip()
        except Exception:  # noqa: BLE001
            pass
        rel = c.split("/make_kong/")[-1].rsplit("/", 1)[0]
        m = re.search(r"pid (\d+)", info or "")
        live = "LIVE" if m and os.path.isdir("/proc/" + m.group(1)) else "STALE"
        print("   %-28s %-5s %s" % (rel.replace("selector", "s").replace("layout", "l"), live, info))

    if show:
        print("\nALL CELLS")
        print("%-8s %-9s %-6s %-6s %-12s %s" % ("cell", "t", "done", "att", "verdict", "steps"))
        for r in rows:
            e = r["exp"]
            nm = "s%d/l%d" % (e["selector"], e["layout"])
            if not r["done"]:
                print("%-8s %-9.4f %-6s %-6s %-12s %s" % (nm, e["t"], "-", "-", "pending", e["budget"]))
                continue
            d = r["d"]
            steps = sum(int(a.get("steps") or 0) for a in (d.get("attempt_outcomes") or []))
            print("%-8s %-9.4f %-6s %-6s %-12s %s" %
                  (nm, e["t"], "yes", d.get("attempts"), r["verdict"], steps))


if __name__ == "__main__":
    main()
