#!/usr/bin/env python
"""Verify replay-regenerated ARM4 cells (serial / random-access ONLY).

Derived from `_arm4_review/verify156.py` (the accepted verifier for the 146-cell
pilot); adds per-cell `capture_state` and reads several output roots.

Per cell:
  * 3 cameras decode, 640x480 @ 25 fps, frame count == suffix_steps
  * replay block in rerender.json agrees with the encoded clips
  * real verdict (RoboDojo predicate, not the `success` alive flag) is `pass`
  * ghost metric: box frac(grey>150) head-cam f0..f40 of the new clip against the
    frame-rate-aligned reference rollout frame (switch frame + i)

Never decode more than one clip at a time: the 4-way parallel scan mis-decoded 13
cells and manufactured false regressions. Every read here seeks then reads a single
frame from a single open handle.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

BOX = (240, 420, 264, 300)   # x0, x1, y0, y1  (same detector as dfrac.py / audit_f0.py)
THR = 150
CAMS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
GHOST_FRAMES = 41            # f0..f40 inclusive
CLEAN_TOL = 0.005


def read_frames(path, idxs):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {}
    out = {}
    for i in sorted(set(int(x) for x in idxs)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        if ok and fr is not None:
            out[i] = fr
    cap.release()
    return out


def frac(img):
    if img is None:
        return None, None
    x0, x1, y0, y1 = BOX
    g = img[y0:y1, x0:x1]
    g = g.mean(axis=2) if g.ndim == 3 else g
    return float((g > THR).mean()), float(g.mean())


def probe(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    info = {"w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": round(float(cap.get(cv2.CAP_PROP_FPS)), 3),
            "count_meta": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    n = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        n += 1
    cap.release()
    info["frames"] = n
    return info


def ref_index(switch_step, L):
    nf = int(round(1.02 * L))
    sr = int(round(nf / 1.02))
    return int(round(switch_step * nf / sr)), nf, sr


def first_clean(fracs, ref_frac, tol=CLEAN_TOL):
    for i, f in enumerate(fracs):
        if f is not None and ref_frac is not None and f <= ref_frac + tol:
            return i
    return None


def grade(delta):
    if delta is None:
        return "fail"
    if delta > 0.05:
        return "fail"
    return "pass" if delta <= 0.02 else "pass_relaxed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/mnt/public/hhx/Sim/delivery_20261118/data/arm4")
    ap.add_argument("--queue", required=True)
    ap.add_argument("--outs", nargs="+", required=True)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    root = Path(args.root)
    outs = [Path(o).resolve() for o in args.outs]
    rels = [l.strip() for l in open(args.queue) if l.strip() and not l.startswith("#")]
    with (root / "MANIFEST.tsv").open(newline="") as fh:
        man = {r["rel_dir"]: r for r in csv.DictReader(fh, delimiter="\t")}

    rows = []
    for rel in rels:
        rec = {"cell": rel, "problems": []}
        res = None
        for o in outs:
            p = o / rel / "rerender.json"
            if p.is_file():
                res = json.loads(p.read_text())
                rec["out_root"] = str(o)
                break
        if res is None:
            rec.update({"problems": ["no_rerender_json"], "gate": "missing"})
            rows.append(rec)
            print(f"{rel:60s} MISSING", flush=True)
            continue

        m = man[rel]
        L = int(m["task_L"])
        attempt = int(res.get("attempt"))
        expected = int(res["suffix_steps"])
        switch = int(res["switch_step"])
        ridx, nf, sr = ref_index(switch, L)
        rec.update({"task": m["task"], "pass": m["pass"], "policy": m["policy"],
                    "attempt": attempt, "suffix_steps": expected, "switch_step": switch,
                    "L": L, "ref_idx_aligned": ridx, "ref_nf": nf, "ref_sr": sr,
                    "t": m.get("t")})
        cap = res.get("takeover_capture") or res.get("objstate_takeover") or {}
        rec["capture_state"] = "present" if cap.get("path") or cap.get("ok") is True else "absent"
        rec["capture_info"] = cap or None

        cams = {}
        for cam in CAMS:
            p = Path(rec["out_root"]) / rel / f"attempt{attempt}_{cam}_success.mp4"
            if not p.is_file():
                rec["problems"].append(f"missing_{cam}")
                cams[cam] = None
                continue
            info = probe(p)
            cams[cam] = info
            if info is None:
                rec["problems"].append(f"{cam}_undecodable")
                continue
            if info["frames"] != expected:
                rec["problems"].append(f"{cam}_frames_{info['frames']}_ne_{expected}")
            if (info["w"], info["h"]) != (640, 480):
                rec["problems"].append(f"{cam}_res_{info['w']}x{info['h']}")
            if abs(info["fps"] - 25.0) > 0.6:
                rec["problems"].append(f"{cam}_fps_{info['fps']}")
        rec["cams"] = cams
        head = cams.get("cam_head")

        rep = res.get("replay") or {}
        rf = rep.get("frames") or {}
        rec["replay_frames"] = rf
        rec["max_joint_error_rad"] = rep.get("max_joint_error_rad")
        if rf and set(rf) != set(CAMS):
            rec["problems"].append("replay_frames_missing_cam")
        if rf and any(int(v) != expected for v in rf.values()):
            rec["problems"].append("replay_frames_ne_suffix_steps")

        rv = res.get("real_verdict") or {}
        rec["real_reward"] = rv.get("reward")
        rec["real_verdict"] = rv.get("verdict")
        rec["real_reason"] = rv.get("reason")
        rec["success_flag"] = res.get("success")
        rec["success_before_suffix"] = res.get("success_before_suffix")
        rec["velocity"] = (res.get("restore_report") or {}).get("fluid")
        rec["refresh_surface"] = res.get("refresh_surface")
        rec["wall_s"] = res.get("wall_s")
        if rv.get("verdict") != "pass":
            rec["problems"].append(f"real_verdict_{rv.get('verdict')}")

        if head and head["frames"] > 0:
            new_p = Path(rec["out_root"]) / rel / f"attempt{attempt}_cam_head_success.mp4"
            got = read_frames(new_p, range(min(GHOST_FRAMES, head["frames"])))
            nf_fracs = [frac(got.get(i))[0] for i in range(len(got))]
            rec["new_f0"] = nf_fracs[0] if nf_fracs else None
            rec["new_fracs"] = [round(x, 4) if x is not None else None for x in nf_fracs]

            obj = Path(res["objstate"])
            ref_p = obj.with_name("rollout_cam_head_fail.mp4")
            ref = read_frames(ref_p, [ridx + i for i in range(len(got))])
            ref_fracs = [frac(ref.get(ridx + i))[0] for i in range(len(got))]
            rec["ref_fracs"] = [round(x, 4) if x is not None else None for x in ref_fracs]
            rec["ref_path"] = str(ref_p)
            r0 = ref_fracs[0] if ref_fracs else None
            rec["ref_f0"] = r0
            if r0 is None:
                rec["problems"].append("ref_frame_unreadable")

            deliv = root / rel / f"attempt{attempt}_cam_head_success.mp4"
            dprobe = probe(deliv) if deliv.is_file() else None
            rec["delivered_frames"] = dprobe["frames"] if dprobe else None
            d0 = 0
            if dprobe and dprobe["frames"] >= expected:
                d0 = dprobe["frames"] - expected
            rec["delivered_switch_frame"] = d0
            dgot = read_frames(deliv, [0, d0]) if deliv.is_file() else {}
            rec["delivered_f0"] = frac(dgot.get(0))[0]
            rec["delivered_at_switch"] = frac(dgot.get(d0))[0]

            # descriptive picture agreement at f0 (the only frame with a
            # ground-truth-equivalent reference): full-frame NCC / MAD on the head cam
            _n0, _r0 = got.get(0), ref.get(ridx)
            if _n0 is not None and _r0 is not None and _n0.shape == _r0.shape:
                _a = _n0.astype(np.float32).mean(axis=2)
                _b = _r0.astype(np.float32).mean(axis=2)
                rec["ncc_f0"] = round(float(np.corrcoef(_a.ravel(), _b.ravel())[0, 1]), 4)
                rec["mad_f0"] = round(float(np.abs(_a - _b).mean()), 3)
            if rec["new_f0"] is not None and r0 is not None:
                rec["delta_vs_ref"] = round(rec["new_f0"] - r0, 4)
            else:
                rec["delta_vs_ref"] = None
            if rec.get("delivered_at_switch") is not None and rec["new_f0"] is not None:
                rec["delta_before_after"] = round(rec["delivered_at_switch"] - rec["new_f0"], 4)
            rec["frames_to_clean"] = first_clean(nf_fracs, r0)
            rec["ghosted_frames_f0_40"] = sum(
                1 for a, b in zip(nf_fracs, ref_fracs)
                if a is not None and b is not None and a > b + CLEAN_TOL)
            rec["ghost_after_mean"] = round(
                float(np.mean([x for x in nf_fracs if x is not None])), 4) if nf_fracs else None
            g = grade(rec["delta_vs_ref"])
            if rec["problems"]:
                g = "fail" if g in ("pass", "pass_relaxed") else g
            rec["gate"] = g
        else:
            rec["gate"] = "fail"

        rec["problems"] = sorted(set(rec["problems"]))
        rows.append(rec)
        print(f"{rel:60s} gate={rec['gate']:13s} f0={rec.get('new_f0')} "
              f"ref={rec.get('ref_f0')} d={rec.get('delta_vs_ref')} "
              f"clean@{rec.get('frames_to_clean')} ncc={rec.get('ncc_f0')} cap={rec['capture_state']} "
              f"probs={rec['problems']}", flush=True)

    Path(args.json).write_text(json.dumps(rows, indent=1) + "\n")
    ok = [r for r in rows if r.get("gate") in ("pass", "pass_relaxed")]
    print(f"\nTOTAL {len(rows)} · publishable {len(ok)} · "
          f"withheld {len(rows) - len(ok)} · wrote {args.json}")


if __name__ == "__main__":
    main()
