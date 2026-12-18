#!/usr/bin/env python3
"""Snapshot-only re-render vs the delivered original clip: NCC / MAD / verdict."""
import glob, json, os, sys
import numpy as np
import cv2

SNAP = "/mnt/public/hhx/Sim/v2/_tko_capture/out/snap_mf"
jobs = json.load(open(os.path.join(SNAP, "jobs.json")))


def frames(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()
    return out


def stats(a, b):
    a = a.astype(np.float64).ravel(); b = b.astype(np.float64).ravel()
    d = a - b
    mad = float(np.mean(np.abs(d)))
    ncc = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 and b.std() > 1e-9 else float("nan")
    return mad, ncc


rows = []
for j in jobs:
    stem, task, L = j["stem"], j["task"], j["L"]
    task = j["task"]
    if "selector" in j:
        sel, lay, t = int(j["selector"]), int(j["layout"]), float(j["t"])
    else:                      # variant entries built from a cell's stem only
        tail = stem.split("_s")[-1]
        sel = int(tail.split("_")[0]); lay = int(stem.split("_l")[-1].split("_")[0])
        t = float(stem.split("_t")[-1].split("_")[0])
    mine_dir = os.path.join(SNAP, stem, "out", task, f"selector{sel}", f"layout{lay}", "t%g" % t)
    rr = os.path.join(mine_dir, "rerender.json")
    rec = json.load(open(rr)) if os.path.exists(rr) else None
    row = {"stem": stem, "task": task, "rerender_json": os.path.exists(rr),
           "verdict": (rec or {}).get("real_verdict", {}).get("verdict"),
           "reward": (rec or {}).get("real_verdict", {}).get("reward"),
           "cams": {}, "frames": None}
    if rec:
        row["wall_s"] = rec.get("wall_s")
        row["refresh_surface"] = (rec.get("refresh_surface") or {}).get("objects")
        row["success_flag"] = rec.get("success")
        row["restore_types"] = list((rec.get("restore_report") or {}).get("types", {}).keys())
    for cam in ("head", "left_wrist", "right_wrist"):
        a = glob.glob(os.path.join(mine_dir, f"attempt{j['attempt']}_cam_{cam}_success.mp4"))
        b = glob.glob(os.path.join(j["deliv_dir"], f"attempt{j['attempt']}_cam_{cam}_success.mp4"))
        if not a or not b:
            row["cams"][cam] = "missing(new)" if not a else "missing(orig)"
            continue
        fa, fb = frames(a[0]), frames(b[0])
        n = min(len(fa), len(fb))
        row["frames"] = [len(fa), len(fb)]
        if n == 0:
            row["cams"][cam] = "empty"
            continue
        idx = sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1})
        per = {}
        for i in idx:
            mad, ncc = stats(fa[i], fb[i])
            per[str(i)] = {"mad": round(mad, 3), "ncc": round(ncc, 4)}
        allmad, allncc = [], []
        for i in range(n):
            mad, ncc = stats(fa[i], fb[i])
            allmad.append(mad); allncc.append(ncc)
        # the delivered clip may carry pre-roll frames (offset = 1 + switch - anchor)
        best = None
        if n > 10:
            scores = []
            sub = list(range(0, n, max(1, n // 8)))[:8]
            for off in range(0, min(97, len(fb) - 3)):
                ii = [i for i in sub if 0 <= i + off < len(fb)]
                if len(ii) < 3:
                    continue
                m = np.mean([stats(fa[i], fb[i + off])[1] for i in ii])
                scores.append((round(float(m), 4), off))
            if scores:
                bo = max(scores)
                best = {"offset": bo[1], "ncc": bo[0],
                        "mad": round(float(np.mean([stats(fa[i], fb[i + bo[1]])[0]
                                                   for i in range(min(len(fa), len(fb) - bo[1]))])), 3)}
        row["cams"][cam] = {"n": n, "at_frames": per,
                            "mean_mad": round(float(np.mean(allmad)), 3),
                            "mean_ncc": round(float(np.mean(allncc)), 4),
                            "best_offset": best}
    rows.append(row)
    print(json.dumps(row)[:600], flush=True)

json.dump(rows, open(os.path.join(SNAP, "measure_mf.json"), "w"), indent=1)
print("\n=== SUMMARY ===")
for r in rows:
    h = (r["cams"] or {}).get("head")
    hs = f"head ncc={h['mean_ncc']} mad={h['mean_mad']} n={h['n']}" if isinstance(h, dict) else f"head {h}"
    print(f"{r['stem']:<32} verdict={str(r['verdict']):<6} reward={r['reward']} {hs} frames={r['frames']}")
