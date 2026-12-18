#!/usr/bin/env python3
"""r1124: snapshot-only re-render vs the RECORDED takeover clip -> NCC / MAD / real verdict."""
import glob, json, os, sys
import numpy as np
import cv2

OUTROOT = sys.argv[1] if len(sys.argv) > 1 else "/mnt/public/hhx/Sim/v2/farm_r1124/snaprr"
JOBS = sys.argv[2] if len(sys.argv) > 2 else os.path.join(OUTROOT, "jobs", "jobs.json")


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
    ncc = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 and b.std() > 1e-9 else float("nan")
    return float(np.mean(np.abs(d))), ncc


rows = []
for j in json.load(open(JOBS)):
    stem, task = j["stem"], j["task"]
    row = [l.rstrip("\n").split("\t") for l in open(j["cells"])][0]
    sel, lay, t = int(row[0]), int(row[1]), float(row[2])
    sw, att = int(row[5]), int(j["attempt"])
    mine = os.path.join(OUTROOT, stem, task, f"selector{sel}", f"layout{lay}", "t%g" % t)
    rec_dir = j["tko_dir"]
    rj = os.path.join(mine, "rerender.json")
    rec = json.load(open(rj)) if os.path.exists(rj) else None
    e = {"stem": stem, "task": task, "t": t, "switch_step": sw, "attempt": att,
         "npz_frames": j["n_frames"], "anchor_step": j["anchor_step"],
         "verdict": ((rec or {}).get("real_verdict") or {}).get("verdict"),
         "reward": ((rec or {}).get("real_verdict") or {}).get("reward"),
         "recorded_verdict": (lambda p: (json.load(open(p)).get("real_verdict") or {}).get("verdict")
                              if os.path.exists(p) else None)(
                                 os.path.join(rec_dir, f"attempt{att}_episode.json")),
         "rerender_json": os.path.exists(rj), "cams": {}}
    for cam in ("head", "left_wrist", "right_wrist"):
        a = glob.glob(os.path.join(mine, f"attempt*_cam_{cam}_*.mp4"))
        b = glob.glob(os.path.join(rec_dir, f"attempt{att}_cam_{cam}_*.mp4"))
        if not a or not b:
            e["cams"][cam] = "missing(new)" if not a else "missing(orig)"
            continue
        fa, fb = frames(a[0]), frames(b[0])
        n = min(len(fa), len(fb))
        if n == 0:
            e["cams"][cam] = "empty"; continue
        # the recorded clip can carry pre-roll frames: search a small offset window
        best = None
        if n > 10 and len(fb) - n > 1:
            sub = list(range(0, n, max(1, n // 8)))[:8]
            sc = []
            for off in range(0, min(97, len(fb) - 3)):
                ii = [i for i in sub if i + off < len(fb)]
                if len(ii) < 3:
                    continue
                sc.append((float(np.mean([stats(fa[i], fb[i + off])[1] for i in ii])), off))
            if sc:
                m, off = max(sc)
                best = {"offset": off, "ncc": round(m, 4)}
        off = best["offset"] if best else 0
        mad, ncc = [], []
        for i in range(min(n, len(fb) - off)):
            d, c = stats(fa[i], fb[i + off])
            mad.append(d); ncc.append(c)
        e["cams"][cam] = {"n": n, "n_frames_orig": len(fb),
                          "mean_ncc": round(float(np.mean(ncc)), 4),
                          "mean_mad": round(float(np.mean(mad)), 3),
                          "best": best}
    rows.append(e)
    print(json.dumps(e), flush=True)

json.dump(rows, open(os.path.join(OUTROOT, "measure.json"), "w"), indent=1)
ok = [r for r in rows if r["verdict"]]
print("\n== summary: %d/%d re-rendered, verdicts=%s" % (
    len(ok), len(rows), {v: sum(1 for r in rows if r["verdict"] == v)
                         for v in set(r["verdict"] for r in rows)}))
