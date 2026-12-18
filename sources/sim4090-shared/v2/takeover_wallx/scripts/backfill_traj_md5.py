#!/usr/bin/env python3
"""Backfill DAgger provenance (traj path/md5/source/expert fields) into all attempt/b3 jsons.
No simulation needed. Mapping (task, sel, lay) -> traj comes from the cells_*.txt files
(fallback: farm_sync glob). Idempotent.
Usage: backfill_traj_md5.py [out_root ...]
"""
import glob, hashlib, json, os, sys

DEFAULT_ROOTS = ["/mnt/public/hhx/Sim/v2/dagger_v1/wallx",
                 "/mnt/public/hhx/Sim/v2/dagger_v1/wallx_n2"]
QUALITY = {"pour_liquid_into_cup": "weak"}
CACHE = {}


def md5(path):
    if path in CACHE:
        return CACHE[path]
    h = hashlib.md5()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        out = h.hexdigest()
    except Exception:
        out = None
    CACHE[path] = out
    return out


def task_from_path(p):
    b = os.path.basename(p).lower()
    if "fold" in b:
        return "fold_clothes"
    if "pour" in b:
        return "pour_liquid_into_cup"
    if "make_kong" in b:
        return "make_kong"
    if "build_tower" in b:
        return "build_tower"
    if "stack_bowls" in b:
        return "stack_bowls"
    if "put_bottles" in b:
        return "put_bottles_into_dustbin"
    return "unknown"


def build_map(roots):
    m = {}
    for root in roots:
        for cf in glob.glob(root + "/cells_*.txt"):
            for line in open(cf):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                p = line.split("\t") if "\t" in line else line.split()
                if len(p) < 4:
                    continue
                key = (task_from_path(cf), int(p[0]), int(p[1]))
                m.setdefault(key, p[3])
    return m


def lookup(m, task, sel, lay):
    t = m.get((task, sel, lay))
    if t and t != "-" and os.path.exists(t):
        return t
    for src in ("local", "node2_local", "node1", "node2"):
        cand = "/mnt/public/hhx/Sim/v2/farm_sync/%s/%s/selector%d/layout%d/traj.npz" % (src, task, sel, lay)
        if os.path.exists(cand):
            return cand
    return None


def patch_json(path, prov):
    try:
        d = json.load(open(path))
    except Exception:
        return False
    changed = False
    for k, v in prov.items():
        if d.get(k) in (None, "") and v is not None:
            d[k] = v
            changed = True
    if changed:
        with open(path, "w") as f:
            json.dump(d, f, indent=2)
    return changed


def main():
    roots = sys.argv[1:] or DEFAULT_ROOTS
    m = build_map(roots)
    print("mapping keys:", len(m))
    n_cells = n_ep = n_b3 = 0
    for root in roots:
        if not os.path.isdir(root):
            continue
        for cell in glob.glob(root + "/*/selector*/layout*/t*/"):
            parts = cell.rstrip("/").split("/")
            tv, lay_s, sel_s = parts[-1], parts[-2], parts[-3]
            task = parts[-4]
            sel, lay = int(sel_s.replace("selector", "")), int(lay_s.replace("layout", ""))
            traj = lookup(m, task, sel, lay)
            prov = {"expert_model": "wallx", "expert_quality": QUALITY.get(task, "strong")}
            if traj:
                prov["traj"] = traj
                prov["traj_md5"] = md5(traj)
                prov["source"] = traj.split("/")[traj.split("/").index("farm_sync") + 1] if "farm_sync" in traj.split("/") else "unknown"
            patched_any = False
            for ep in glob.glob(cell + "attempt*_episode.json"):
                e = {}
                try:
                    e = json.load(open(ep))
                except Exception:
                    continue
                if e.get("L"):
                    prov2 = dict(prov)
                    prov2["T_over_L"] = round(float(e.get("switch_step", 0)) / float(e["L"]), 6)
                else:
                    prov2 = prov
                if patch_json(ep, prov2):
                    n_ep += 1
                patched_any = True
            if patched_any:
                n_cells += 1
            if os.path.exists(cell + "best_of_3.json"):
                if patch_json(cell + "best_of_3.json", prov):
                    n_b3 += 1
    print("backfilled: cells=%d episodes=%d b3=%d" % (n_cells, n_ep, n_b3))


if __name__ == "__main__":
    main()
