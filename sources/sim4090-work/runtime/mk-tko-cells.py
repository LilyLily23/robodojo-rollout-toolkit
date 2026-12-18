#!/usr/bin/env python3
"""Build WallX takeover cells files for the r1124 farm (restore mode, 7 columns).

Failure rule  : the REAL verdict (attempt-independent): episode.json["real_verdict"]
                -> verdict == "pass" means no takeover; anything else is a failure.
Switch point  : E-derived, per the delivery's own relation
                    restore_step = round(t * L) + 25        (25 steps = 1 s)
                E = min(E_flora, E_drop); E_flora needs FLORA frame scores (offline,
                not available for fresh videos), so:
                  * E_drop  : first drop of episode.json["score_curve"]  (when numeric)
                  * fallback: the delivered t of the SAME (pass,task,selector,layout)
                              cell, which was E-derived from FLORA on the previous
                              draw of that cell  -> recorded per row in the summary.
Usage: mk_tko_cells.py <farm_root> <out_dir> [--passes clean1,clean2]
"""
import glob, json, os, sys, collections

L_TASK = {"pour_liquid_into_cup": 400, "fold_clothes": 500,
          "build_tower": 1050, "make_kong": 600, "stack_bowls": 800,
          "put_bottles_into_dustbin": 700}
DELIV_TSV = os.environ["RD_DELIVERY_REF"]


def e_drop(curve):
    """compute_E rule 3: first step whose score is lower than the previous point."""
    prev = None
    for step, val in (curve or []):
        if val is None:
            continue
        if prev is not None and val < prev:
            return int(step)
        prev = val
    return None


def load_ref(path):
    ref = {}
    with open(path) as stream:
        for line in stream:
            p = line.rstrip("\n").split("\t")
            if len(p) != 10:
                raise ValueError(f"Expected ten columns in {path}")
            ref[(p[9], p[0], int(p[1]), int(p[2]))] = float(p[3])
    return ref


def main():
    root, outdir = os.path.abspath(sys.argv[1]), sys.argv[2]
    passes = ["clean1", "clean2"]
    if "--passes" in sys.argv:
        passes = sys.argv[sys.argv.index("--passes") + 1].split(",")
    ref = load_ref(DELIV_TSV)
    os.makedirs(outdir, exist_ok=True)
    rows = collections.defaultdict(list)
    summary = []
    for pas in passes:
        for task in L_TASK:
            L = L_TASK[task]
            for ep in sorted(glob.glob(os.path.join(root, pas, task, "selector*", "layout*", "episode.json"))):
                d = os.path.dirname(ep)
                sel = int(os.path.basename(os.path.dirname(d)).replace("selector", ""))
                lay = int(os.path.basename(d).replace("layout", ""))
                try:
                    e = json.load(open(ep))
                except Exception:
                    continue
                rv = e.get("real_verdict") or {}
                verdict = rv.get("verdict")
                if verdict == "pass":
                    continue                      # no takeover on a passing rollout
                if not os.path.exists(os.path.join(d, "objstate.npz")):
                    continue
                steps = int(e.get("steps") or L)
                E = e_drop(e.get("score_curve"))
                src = "E_drop"
                # a "drop" on the last sampled point is not a usable handover point
                if E is not None and E >= 0.85 * L:
                    E, src = None, "E_drop_rejected_late"
                if E is None:
                    E = ref.get((pas, task, sel, lay))
                    src = "delivered_t(flora)"
                    if E is None:
                        continue
                    E = int(round(E * L))
                t = E / float(L)
                if t > 0.85:
                    continue
                sw = max(25, min(int(round(t * L)) + 25, steps - 25))
                rows[(pas, task)].append(
                    [str(sel), str(lay), "%.6f" % t,
                     os.path.join(d, "traj.npz"), os.path.join(d, "objstate.npz"),
                     str(sw), pas])
                summary.append({"pass": pas, "task": task, "selector": sel, "layout": lay,
                                "verdict": verdict, "E_source": src, "E": E, "t": t,
                                "switch_step": sw, "steps": e.get("steps"),
                                "wall_s": e.get("wall_s")})
    for (pas, task), rws in sorted(rows.items()):
        fn = os.path.join(outdir, f"{pas}__{task}.cells")
        with open(fn, "w") as f:
            for r in rws:
                f.write("\t".join(r) + "\n")
        print("wrote %s  n=%d" % (fn, len(rws)))
    json.dump(summary, open(os.path.join(outdir, "failures.json"), "w"), indent=1)
    print("failures:", len(summary),
          collections.Counter((s["pass"], s["task"]) for s in summary))
    print("E_source:", collections.Counter(s["E_source"] for s in summary))


if __name__ == "__main__":
    main()
