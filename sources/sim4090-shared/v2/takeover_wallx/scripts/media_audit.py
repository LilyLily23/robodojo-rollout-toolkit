#!/usr/bin/env python3
"""Audit: every completed cell must have 3-cam mp4 in its media root.
Usage: media_audit.py [--json out.json]"""
import glob, json, os, sys

ROOTS = {
    "/mnt/public/hhx/Sim/v2/dagger_v1/wallx": "/mnt/public/hhx/Sim/rd_media_dagger/wallx",
    "/mnt/public/hhx/Sim/v2/dagger_v1/wallx_n2": "/mnt/public/hhx/Sim/rd_media_dagger/wallx_n2",
    "/mnt/public/hhx/Sim/v2/dagger_v1/wallx_src2": "/mnt/public/hhx/Sim/rd_media_dagger/wallx_src2",
}
CAMS = ["head", "left_wrist", "right_wrist"]


def main():
    res = {"missing": [], "partial": [], "ok": 0}
    for out, med in ROOTS.items():
        if not os.path.isdir(out):
            continue
        for b in glob.glob(out + "/*/selector*/layout*/t*/best_of_3.json"):
            cell = os.path.dirname(b)
            rel = os.path.relpath(cell, out)
            mdir = os.path.join(med, rel)
            cams = set()
            if os.path.isdir(mdir):
                for f in glob.glob(mdir + "/*cam_*.mp4"):
                    b = os.path.basename(f)
                    cam = b.split("_cam_")[1].rsplit(".", 1)[0]
                    for suf in ("_success", "_fail"):
                        if cam.endswith(suf):
                            cam = cam[: -len(suf)]
                    cams.add(cam)
            entry = {"out": out, "rel": rel}
            if not cams:
                res["missing"].append(entry)
            elif not all(c in cams for c in CAMS):
                entry["cams"] = sorted(cams)
                res["partial"].append(entry)
            else:
                res["ok"] += 1
    print("media audit: ok=%d missing=%d partial=%d" % (res["ok"], len(res["missing"]), len(res["partial"])))
    for k in ("missing", "partial"):
        for e in res[k][:80]:
            print(" ", k, e["out"].split("/")[-1], e["rel"], e.get("cams", ""))
    out = "/mnt/public/hhx/Sim/v2/dagger_v1/wallx/MEDIA_AUDIT.json"
    json.dump(res, open(out, "w"), indent=1)
    print("written:", out)


if __name__ == "__main__":
    main()
