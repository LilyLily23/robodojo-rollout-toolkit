#!/usr/bin/env python3
"""Long-range action divergence between a T>0 takeover run and the same-seed T=0 run.
Reports per-chunk divergence (chunks 1,2,3,5,10,20) and cumulative divergence
(steps 0..m) for left/right EE-pose action streams."""
import os, numpy as np
WALLX = "/mnt/public/hhx/Sim/v2/takeover_wallx/make_kong/selector2/layout0"
VPP2 = "/mnt/public/hhx/Sim/v2/takeover/make_kong/selector2/layout0"
K = ("suffix_action_left_ee_pose", "suffix_action_right_ee_pose")
ARM = ("L", "R")

def load(root, t):
    p = os.path.join(root, "t%g" % t, "attempt1_suffix.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=True)
    return [np.asarray(z[k], dtype=np.float64) for k in K]

def div(x0, xT, lo, hi):
    a = x0[lo:hi]; b = xT[lo:hi]
    n = min(len(a), len(b))
    if n == 0:
        return None
    a = a[:n]; b = b[:n]
    return float(np.abs(b - a).mean() / (np.concatenate([a, b]).std() + 1e-9))

def report(name, root, Ts, base_t):
    a0 = load(root, base_t)
    if a0 is None:
        print("%s: no T=0 baseline" % name); return
    print("==", name)
    for T in Ts:
        aT = load(root, T)
        if aT is None:
            print("  T=%g: missing" % T); continue
        line = "  T=%-5g" % T
        chunks = [1, 2, 3, 5, 10, 20]
        vals = []
        for c in chunks:
            lo, hi = (c - 1) * 16, c * 16
            d = [div(x0, xT, lo, hi) for x0, xT in zip(a0, aT)]
            vals.append("%s/%s" % tuple("%.4f" % (v if v is not None else float("nan")) for v in d))
        line += "  chunks[%s]=" % ",".join(str(c) for c in chunks) + "[" + "; ".join(vals) + "]"
        print(line)
        cums = [16, 48, 96, 160, 320]
        cvals = []
        for m in cums:
            d = [div(x0, xT, 0, m) for x0, xT in zip(a0, aT)]
            cvals.append("%s/%s" % tuple("%.4f" % (v if v is not None else float("nan")) for v in d))
        print("         cum[%s]=[" % ",".join(str(m) for m in cums) + "; ".join(cvals) + "]")

if __name__ == "__main__":
    report("WallX (vs WallX T=0)", WALLX, (0.05, 0.1), 0.0)
    report("VPP2 (vs VPP2 T=0)", VPP2, (0.02, 0.05, 0.1, 0.2), 0.0)
