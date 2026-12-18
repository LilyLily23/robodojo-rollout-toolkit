#!/usr/bin/env python3
"""Pre-execution trigger feature: 'action-burst' onset from a pi0.5 farm rollout.

Input: farm traj.npz (action_*/state_*/ee_*_joint_state arrays) or a list of them.
Output per rollout: n_steps, median_ee_speed, first_burst_step (first step of a
sustained run of >BURST_RATIO x median EE speed), peak_step, peak_speed,
burst_ratio, first_fast_step (>3x median), plus early-termination flag from
episode.json when present.

Rationale (n1-expert 2026-10-30): in make_kong the physical damage becomes
visible ~step 210 while pi0.5's first large sweep starts ~step 60 -> a
"consequence" trigger is ~150 steps too late; the burst onset is a pre-execution
feature usable by EnsembleDAgger/DiffDAgger-style triggers.

Usage:
  first_burst_scan.py <traj.npz ...>            # explicit files
  first_burst_scan.py --tree <root>             # scan <root>/**/traj.npz
  first_burst_scan.py --tree <root> --json      # machine-readable
"""
import sys, os, json, glob
import numpy as np

BURST_RATIO = 5.0
FAST_RATIO = 3.0
SUSTAIN = 3

def metrics(traj_path):
    z = np.load(traj_path, allow_pickle=True)
    keys = sorted(k for k in z.files if k.startswith("ee_") and k.endswith("_joint_state"))
    if not keys:
        return None
    ees = [z[k][:, :3].astype(np.float64) for k in keys]
    n = min(e.shape[0] for e in ees)
    sp = np.zeros(max(0, n - 1))
    for e in ees:
        sp += np.linalg.norm(np.diff(e[:n], axis=0), axis=1)
    if len(sp) < SUSTAIN + 2:
        return dict(n_steps=n, error="too_short")
    med = float(np.median(sp)) or 1e-9
    burst = None
    for i in range(1, len(sp) - SUSTAIN + 1):
        if all(sp[i + j] > BURST_RATIO * med for j in range(SUSTAIN)):
            burst = i + 1
            break
    fast = next((i + 1 for i in range(len(sp)) if sp[i] > FAST_RATIO * med), None)
    pk = int(np.argmax(sp)) + 1
    cum = np.cumsum(sp)
    m = dict(n_steps=n, median_ee_speed=round(med, 6),
             first_burst_step=burst, peak_step=pk, peak_speed=round(float(sp.max()), 6),
             burst_ratio=round(float(sp.max()) / med, 2), first_fast_step=fast,
             cum50_step=int(np.searchsorted(cum, 0.5 * cum[-1])) + 1)
    ep = os.path.join(os.path.dirname(traj_path), "episode.json")
    if os.path.exists(ep):
        try:
            e = json.load(open(ep))
            m["episode"] = {k: e.get(k) for k in
                            ("success", "steps", "suffix_steps", "status", "wall_s", "seed", "layout")
                            if k in e}
        except Exception:
            pass
    m["path"] = traj_path
    return m

def main():
    args = sys.argv[1:]
    as_json = "--json" in args
    roots, files = [], []
    if "--tree" in args:
        roots = [args[args.index("--tree") + 1]]
    files = [a for a in args if not a.startswith("--") and a not in roots]
    for r in roots:
        files += sorted(glob.glob(os.path.join(r, "**", "traj.npz"), recursive=True))
    if not files:
        print("usage: first_burst_scan.py <traj.npz ...> | --tree <root> [--json]")
        return 1
    out = []
    for f in files:
        try:
            m = metrics(f)
        except Exception as e:
            m = dict(path=f, error=str(e))
        out.append(m)
    if as_json:
        print(json.dumps(out, indent=1))
    else:
        print("| rollout | n_steps | median_EE | first_burst | peak_step | peak_speed | burst_ratio | cum50 | episode.success |")
        print("|---|---|---|---|---|---|---|---|---|")
        for m in out:
            if m is None: continue
            p = m.get("path", "").replace("/mnt/public/hhx/Sim/v2/farm_sync/", "").replace("/traj.npz", "")
            ep = m.get("episode") or {}
            print("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                p, m.get("n_steps"), m.get("median_ee_speed"), m.get("first_burst_step"),
                m.get("peak_step"), m.get("peak_speed"), m.get("burst_ratio"), m.get("cum50_step"),
                ep.get("success", "?")))
    return 0

if __name__ == "__main__":
    sys.exit(main())
