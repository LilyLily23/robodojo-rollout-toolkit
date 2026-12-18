#!/usr/bin/env python
"""Aggregate the campaign into the numbers for the report / README / handoff."""
import csv, json, statistics as st, sys
from collections import Counter, defaultdict
from pathlib import Path

camp = Path("/mnt/public/hhx/Sim/v2/_replay_campaign")
root = Path("/mnt/public/hhx/Sim/delivery_20261118/data/arm4")
recs = json.loads((camp / "verify/final.json").read_text())
before = {r["cell"]: r for r in csv.DictReader((camp / "REAL_VERDICT.before.tsv").open(newline=""), delimiter="\t")}
after = {r["cell"]: r for r in csv.DictReader((root / "REAL_VERDICT.tsv").open(newline=""), delimiter="\t")}
TASKS = ("pour_liquid_into_cup", "fold_clothes")


def pub(r):
    return (r.get("gate") in ("pass", "pass_relaxed") and r.get("real_verdict") == "pass"
            and not r.get("problems"))


ok = [r for r in recs if pub(r)]
wh = [r for r in recs if not pub(r)]
out = {"verified": len(recs), "published": len(ok), "withheld": len(wh)}

by = defaultdict(lambda: Counter())
for r in recs:
    k = (r["task"], r["pass"])
    by[k]["n"] += 1
    if pub(r):
        by[k]["pub"] += 1
    else:
        by[k]["wh"] += 1
out["by_task_pass"] = {f"{k[0]}|{k[1]}": dict(v) for k, v in sorted(by.items())}

out["withheld_reasons"] = dict(Counter(
    ("real_verdict_fail" if r.get("real_verdict") != "pass" else "picture_fail")
    for r in wh))
out["withheld_detail"] = [{"cell": r["cell"], "task": r["task"], "pass": r["pass"],
                           "gate": r.get("gate"), "real_verdict": r.get("real_verdict"),
                           "real_reason": r.get("real_reason"),
                           "problems": r.get("problems"),
                           "delta_vs_ref": r.get("delta_vs_ref"),
                           "ncc_f0": r.get("ncc_f0")} for r in wh]

f0 = [r["new_f0"] for r in ok if r.get("new_f0") is not None]
d = [r["delta_vs_ref"] for r in ok if r.get("delta_vs_ref") is not None]
ref = [r["ref_f0"] for r in ok if r.get("ref_f0") is not None]
before_f0 = [r["delivered_at_switch"] for r in ok if r.get("delivered_at_switch") is not None]
ftc = [r["frames_to_clean"] for r in ok if r.get("frames_to_clean") is not None]
out["ghost"] = {
    "n": len(f0),
    "f0_new_mean": round(st.mean(f0), 4), "f0_new_max": round(max(f0), 4),
    "f0_ref_mean": round(st.mean(ref), 4), "f0_ref_max": round(max(ref), 4),
    "f0_before_mean": round(st.mean(before_f0), 4) if before_f0 else None,
    "delta_mean": round(st.mean(d), 4), "delta_min": min(d), "delta_max": max(d),
    "frames_to_clean_mean": round(st.mean(ftc), 2), "frames_to_clean_median": st.median(ftc),
    "frames_to_clean_max": max(ftc),
    "clean_at_f0": sum(1 for x in ftc if x == 0), "clean_n": len(ftc),
    "ghosted_frames_f0_40_mean": round(st.mean(
        [r.get("ghosted_frames_f0_40") or 0 for r in ok]), 2),
    "ncc_f0_mean": round(st.mean([r["ncc_f0"] for r in ok if r.get("ncc_f0")]), 4),
    "ncc_f0_min": min([r["ncc_f0"] for r in ok if r.get("ncc_f0")]),
    "mad_f0_mean": round(st.mean([r["mad_f0"] for r in ok if r.get("mad_f0")]), 2),
}
jerr = [r["max_joint_error_rad"] for r in recs if r.get("max_joint_error_rad") is not None]
out["joint_error_rad"] = {"n": len(jerr), "median": st.median(jerr), "p90": sorted(jerr)[int(0.9 * len(jerr))],
                          "max": max(jerr)}
wall = [r["wall_s"] for r in recs if r.get("wall_s")]
out["driver_wall_s"] = {"n": len(wall), "median": st.median(wall), "mean": round(st.mean(wall), 1),
                        "min": min(wall), "max": max(wall)}

flips = []
for r in recs:
    b = before.get(r["cell"], {}).get("real_verdict")
    nw = r.get("real_verdict")
    if b and nw and b != nw:
        flips.append({"cell": r["cell"], "before": b, "now": nw, "published": pub(r),
                      "gate": r.get("gate"), "ncc_f0": r.get("ncc_f0")})
out["verdict_vs_pre_campaign_ledger"] = {
    "n": len([r for r in recs if before.get(r["cell"], {}).get("real_verdict")]),
    "agree": len([r for r in recs if before.get(r["cell"], {}).get("real_verdict") == r.get("real_verdict")]),
    "flips_pass_to_fail": len([f for f in flips if f["before"] == "pass" and f["now"] == "fail"]),
    "flips_fail_to_pass": len([f for f in flips if f["before"] == "fail" and f["now"] == "pass"]),
    "flips_other": len([f for f in flips if {f["before"], f["now"]} - {"pass", "fail"}]),
    "detail": flips}

out["capture_state"] = dict(Counter(r.get("capture_state", "absent") for r in recs))
out["joint_diverged_published"] = [
    {"cell": r["cell"], "max_joint_error_rad": r["max_joint_error_rad"]}
    for r in ok if (r.get("max_joint_error_rad") or 0) > 0.05]
out["joint_diverged_withheld"] = [
    {"cell": r["cell"], "max_joint_error_rad": r["max_joint_error_rad"]}
    for r in wh if (r.get("max_joint_error_rad") or 0) > 0.05]
out["ncc_f0_below_0_9"] = sum(1 for r in ok if (r.get("ncc_f0") or 1) < 0.9)
out["cams_ok_all"] = all(
    (r.get("cams") or {}).get(c) and r["cams"][c]["frames"] == r["suffix_steps"]
    and (r["cams"][c]["w"], r["cams"][c]["h"]) == (640, 480)
    and abs(r["cams"][c]["fps"] - 25.0) < 0.6
    for r in recs for c in ("cam_head", "cam_left_wrist", "cam_right_wrist"))
out["frames_eq_suffix_steps"] = sum(
    1 for r in recs if (r.get("replay_frames") or {}) and
    all(int(v) == r["suffix_steps"] for v in r["replay_frames"].values()))
json.dump(out, open(camp / "final_summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items()
                  if k not in ("withheld_detail",)}, indent=1)[:6000])
