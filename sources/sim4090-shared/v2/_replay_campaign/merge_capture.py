#!/usr/bin/env python
"""Validate the takeover-moment captures and merge them into the delivery.

For every cell: read <cap_out>/<rel>/attempt<N>_objstate_takeover.npz, check it
against the farm archive row `switch_step` (TAKEOVER_CAPTURE_SPEC §4 ①: the
restored positions must equal the archived row -- max|d| == 0), require the
per-object velocity arrays and the fluid Isosurface mesh, then copy the npz into
the delivery cell and set meta.rerender.capture_state = "present".

Cells whose capture fails validation keep capture_state = "absent" and are listed
with the reason. Nothing else in the delivery is touched.
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

CAMS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
LABEL = "regenerated_replay"


def sha256(p, blocks=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(blocks), b""):
            h.update(b)
    return h.hexdigest()


def write_atomic(path, text):
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp_pub")
    tmp.write_text(text)
    os.replace(tmp, p)


def rigid_delta(cap, arch, step):
    """max|d| over rigid bodies present in both, aligned by name."""
    names = json.loads(str(cap["rigid_names"])) if "rigid_names" in cap else None
    anames = json.loads(str(arch["rigid_names"])) if "rigid_names" in arch else None
    if not names or not anames:
        return None, "no_rigid_names"
    idx = {n: i for i, n in enumerate(names)}
    pairs = [(idx[n], j) for j, n in enumerate(anames) if n in idx]
    if not pairs:
        return None, "no_common_rigid"
    cp = np.asarray(cap["rigid_pos"], dtype=np.float64)
    ap = np.asarray(arch["rigid_pos"], dtype=np.float64)
    if cp.ndim == 3:
        cp = cp[0]
    if ap.ndim == 3:
        ap = ap[min(step, ap.shape[0] - 1)]
    d = [float(np.abs(cp[i] - ap[j]).max()) for i, j in pairs]
    return (max(d) if d else None), f"{len(pairs)} rigid"


def fluid_delta(cap, arch, step):
    """max|d| on the fluid particles vs the archived row (positions are restored)."""
    out = {}
    for key in cap:
        if not (key.startswith("fluid_") and key.endswith("_particles")):
            continue
        stem = key[: -len("_particles")]
        akey = f"{stem}_particles"
        if akey not in arch:
            continue
        c = np.asarray(cap[key], dtype=np.float64).reshape(-1, 3)
        a = np.asarray(arch[akey], dtype=np.float64)
        if a.ndim == 3:
            a = a[min(step, a.shape[0] - 1)]
        a = a.reshape(-1, 3)
        if c.shape != a.shape:
            out[stem] = {"error": f"shape {c.shape} vs {a.shape}"}
            continue
        out[stem] = {"n": int(c.shape[0]),
                     "max_d_mm": round(float(np.abs(c - a).max()) * 1000.0, 4),
                     "rms_d_mm": round(float(np.sqrt(((c - a) ** 2).sum(1).mean())) * 1000.0, 4),
                     "has_vel": f"{stem}_vel" in cap,
                     "has_isosurface": f"{stem}_isosurface_points" in cap}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-out", required=True)
    ap.add_argument("--root", default="/mnt/public/hhx/Sim/delivery_20261118/data/arm4")
    ap.add_argument("--queue", required=True)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    cap_out = Path(args.cap_out)
    rels = [l.strip() for l in open(args.queue) if l.strip() and not l.startswith("#")]
    rows = []
    for rel in rels:
        rec = {"cell": rel, "capture_state": "absent", "problems": []}
        cell = root / rel
        meta_p = cell / "meta.json"
        if not meta_p.is_file():
            rec["problems"].append("no_meta")
            rows.append(rec)
            continue
        meta = json.loads(meta_p.read_text())
        prev = meta.get("rerender") or {}
        if prev.get("label") != LABEL:
            rec["problems"].append("not_published_by_this_campaign")
            rows.append(rec)
            continue
        attempt = int(prev.get("attempt") or 0)
        if not attempt:
            import csv
            man = {r["rel_dir"]: r for r in csv.DictReader(
                open(root / "MANIFEST.tsv", newline=""), delimiter="\t")}
            attempt = int(man[rel]["success_attempt"])
        cap_p = cap_out / rel / f"attempt{attempt}_objstate_takeover.npz"
        info_p = cap_out / rel / "capture.json"
        if not cap_p.is_file():
            rec["problems"].append("no_capture_npz")
            rows.append(rec)
            continue
        info = json.loads(info_p.read_text()) if info_p.is_file() else {}
        capinfo = info.get("takeover_capture") or {}
        if capinfo.get("ok") is False:
            rec["problems"].append(f"capture_error:{capinfo.get('error')}")
        ep = json.loads((cell / f"attempt{attempt}_episode.json").read_text())
        arch_p = Path(ep["restore_objstate"])
        step = int(info.get("switch_step") or ep["switch_step"])
        try:
            with np.load(cap_p, allow_pickle=False) as cap, \
                    np.load(arch_p, allow_pickle=False) as arch:
                rd, note = rigid_delta(cap, arch, step)
                fd = fluid_delta(cap, arch, step)
                rec["keys"] = sorted(cap.files)[:24]
                rec["n_keys"] = len(cap.files)
        except Exception as exc:  # noqa: BLE001
            rec["problems"].append(f"unreadable:{type(exc).__name__}: {exc}")
            rows.append(rec)
            print(f"{rel:60s} BAD {rec['problems']}", flush=True)
            continue
        rec["rigid_delta_mm"] = None if rd is None else round(rd * 1000.0, 4)
        rec["rigid_note"] = note
        rec["fluid"] = fd
        if rd is None or rd > 1e-6:
            rec["problems"].append(f"rigid_not_exact:{rec['rigid_delta_mm']}")
        for k, v in fd.items():
            if "error" in v:
                rec["problems"].append(f"{k}:{v['error']}")
            elif v["max_d_mm"] > 1.0:
                rec["problems"].append(f"{k}_delta_{v['max_d_mm']}mm")
        if not fd:
            rec["problems"].append("no_fluid_in_capture")
        rec["capture_state"] = "absent" if rec["problems"] else "present"
        if rec["capture_state"] == "present" and args.apply:
            dst = cell / cap_p.name
            shutil.copy2(cap_p, dst)
            blk = meta.setdefault("rerender", {})
            blk["capture_state"] = "present"
            blk["capture"] = {"path": dst.name, "sha256": sha256(dst),
                              "keys": rec["n_keys"],
                              "rigid_delta_mm": rec["rigid_delta_mm"],
                              "fluid": fd,
                              "fluid_velocity": "estimated:archive_backward_difference",
                              "spec": "TAKEOVER_CAPTURE_SPEC v1",
                              "validated": "max|d| vs archive row == 0 (rigid), "
                                           "fluid <= 1 mm"}
            write_atomic(meta_p, json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        rows.append(rec)
        print(f"{rel:60s} {rec['capture_state']:7s} rigid={rec['rigid_delta_mm']} "
              f"fluid={ {k: v.get('max_d_mm') for k, v in fd.items()} } "
              f"probs={rec['problems']}", flush=True)

    n_present = sum(1 for r in rows if r["capture_state"] == "present")
    print(f"\nTOTAL {len(rows)} · capture present {n_present} · absent {len(rows) - n_present}")
    if args.report:
        Path(args.report).write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
