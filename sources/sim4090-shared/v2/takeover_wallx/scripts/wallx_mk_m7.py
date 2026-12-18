#!/usr/bin/env python3
"""make_kong cross-expert: attempt1 success + M7 (first-16-step action divergence vs T=0,
normalized by action std of the two chunks). Compares WallX tree vs VPP2 tree."""
import glob, json, os, numpy as np
WALLX = "/mnt/public/hhx/Sim/v2/takeover_wallx/make_kong"
VPP2 = "/mnt/public/hhx/Sim/v2/takeover/make_kong"
K = ("suffix_action_left_ee_pose", "suffix_action_right_ee_pose")
NSTEPS = 16

def load_chunks(npz_path):
    try:
        z = np.load(npz_path, allow_pickle=True)
        return [np.asarray(z[k], dtype=np.float64) for k in K]
    except Exception:
        return None

def m7(a0, aT):
    out = []
    for x0, xT in zip(a0, aT):
        if x0.size == 0 or xT.size == 0:
            out.append(None); continue
        m = min(NSTEPS, len(x0), len(xT)); x0 = x0[:m]; xT = xT[:m]
        d = np.abs(xT - x0)
        out.append(float(d.mean() / (np.concatenate([x0, xT]).std() + 1e-9)))
    return out

def cell_info(root, lay, t):
    d = os.path.join(root, "selector2", "layout%d" % lay, "t%g" % t)
    info = {"t": t, "layout": lay, "success": None, "wall": None, "steps": None, "infer": None}
    b3 = os.path.join(d, "best_of_3.json")
    ep = os.path.join(d, "attempt1_episode.json")
    if os.path.exists(b3):
        try: info["success"] = bool(json.load(open(b3)).get("success"))
        except Exception: pass
    if os.path.exists(ep):
        try:
            e = json.load(open(ep))
            info["wall"] = e.get("wall_s"); info["steps"] = e.get("steps")
            info["infer"] = e.get("infer_ms_mean")
            if info["success"] is None: info["success"] = e.get("success")
        except Exception: pass
    return info

def table(root, label, layouts=(0, 1), Ts=(0, 0.02, 0.05, 0.1, 0.2)):
    print("== %s  (%s)" % (label, root))
    base = {}
    for lay in layouts:
        a = load_chunks(os.path.join(root, "selector2", "layout%d" % lay, "t0", "attempt1_suffix.npz"))
        if a: base[lay] = a
    for T in Ts:
        rows = []
        for lay in layouts:
            ci = cell_info(root, lay, T)
            m = [None, None]
            if T > 0 and lay in base:
                aT = load_chunks(os.path.join(root, "selector2", "layout%d" % lay, "t%g" % T, "attempt1_suffix.npz"))
                if aT: m = m7(base[lay], aT)
            rows.append((ci, m))
        okn = sum(1 for ci, _ in rows if ci["success"])
        haven = sum(1 for ci, _ in rows if ci["success"] is not None)
        walls = [ci["wall"] for ci, _ in rows if ci["wall"]]
        aw = round(sum(walls)/len(walls)) if walls else None
        ms = " ".join("l%d:%s" % (ci["layout"], "%.4f/%.4f" % (m[0], m[1]) if m[0] is not None else "-") for ci, m in rows)
        print("  T=%-5g ok=%d/%d wall=%ss  M7(L/R)=%s" % (T, okn, haven if haven else len(rows), aw, ms))

if __name__ == "__main__":
    table(VPP2, "VPP2 baseline (reference scale)")
    print()
    table(WALLX, "WallX expert")
