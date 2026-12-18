#!/usr/bin/env python3
"""Launch the multi-frame capture / snapshot re-render cells on free GPUs.

Rules followed (handover §497-§500): one lane per GPU, gate on >= 9500 MiB free
and *wait* instead of squeezing in, never `ps | grep -c` (liveness is decided by
the log's terminal marker + mtime), never kill anything that is not ours.

usage: dispatch_mf.py cap|rr [concurrency]
"""
import json
import os
import subprocess
import sys
import time

NODES = {
    "n1": dict(port=43605, host="root@guangdong-b-is.cloud.infini-ai.com"),
    "n2": dict(port=43905, host="root@guangdong-b-is.cloud.infini-ai.com"),
}
STAGE = "/mnt/public/hhx/Sim/v2"
BIN = STAGE + "/_tko_capture/bin"
GATE_MIB = 9500
phase = sys.argv[1] if len(sys.argv) > 1 else "cap"
# "capf" = the same cells with the OLD anchor plan (anchor == switch, one frame)
# and the NEW velocity source: isolates the pour-velocity fix from the window fix.
PH = {
    "cap": dict(out="_tko_capture/out/cap_mf", env="", logdir="logs", marker="BATCH SUMMARY"),
    "capf": dict(out="_tko_capture/out/cap_frozen", logdir="logs", marker="BATCH SUMMARY",
                 env="RD_TKO_MF_PRE=0 RD_TKO_MF_MODE=fixed RD_TKO_MF_OUT=%s/_tko_capture/out/cap_frozen " % "/mnt/public/hhx/Sim/v2"),
    "rr": dict(out="_tko_capture/out/snap_mf", env="", logdir="", marker="[rr] DONE attempt"),
}
CFG = PH[phase]
MAXP = int(sys.argv[2]) if len(sys.argv) > 2 else 3
STATE = "/media/star/Work/Sim/_tko_capture/stage/dispatch_%s.json" % phase

CAP = [
    # task, sel, lay, t, switch, L, pass, tag
    ("pour_liquid_into_cup", 0, 12, 0.055, 22, 400, "clean1", "p_c1_s0_l12_t055"),
    ("pour_liquid_into_cup", 2, 0, 0.37, 148, 400, "clean1", "p_c1_s2_l0_t37"),
    ("pour_liquid_into_cup", 0, 39, 0.68, 272, 400, "clean2", "p_c2_s0_l39_t68"),
    ("fold_clothes", 0, 15, 0.144, 72, 500, "clean1", "f_c1_s0_l15_t144"),
    ("fold_clothes", 0, 28, 0.37, 185, 500, "clean1", "f_c1_s0_l28_t37"),
    ("fold_clothes", 0, 38, 0.818, 409, 500, "clean1", "f_c1_s0_l38_t818"),
]
RR = ["pour_liquid_into_cup_s0_l12_t0.055", "pour_liquid_into_cup_s2_l0_t0.37",
      "pour_liquid_into_cup_s0_l39_t0.68", "fold_clothes_s0_l15_t0.144",
      "fold_clothes_s0_l28_t0.37", "fold_clothes_s0_l38_t0.818"]


def sh(node, cmd, timeout=60):
    n = NODES[node]
    return subprocess.run(
        ["ssh", "-o", "ConnectTimeout=15", "-o", "StrictHostKeyChecking=no",
         "-p", str(n["port"]), n["host"], cmd],
        capture_output=True, text=True, timeout=timeout)


def gpu_free():
    """{node: {gpu: free_mib}} for both nodes."""
    out = {}
    for k in NODES:
        try:
            r = sh(k, "nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits")
            out[k] = {}
            for line in r.stdout.strip().splitlines():
                idx, free = line.split(",")
                out[k][int(idx)] = int(float(free))
            # GPUs a running (production) replay lane already sits on
            r2 = sh(k, 'for p in $(pgrep -f rerender_arm4[.]py); do tr "\\0" "\\n" '
                        '< /proc/$p/environ 2>/dev/null | sed -n "s/^CUDA_VISIBLE_DEVICES=//p"; '
                        'done | tr "," "\\n"')
            busy = {int(x) for x in r2.stdout.split() if x.strip().isdigit()}
            out[k]["_busy"] = busy
        except Exception as exc:  # noqa: BLE001
            out[k] = {"_busy": set(), "_err": str(exc)}
    return out


def log_state(kind, tag):
    """('done'|'running'|'failed', logpath, age_s, marker)."""
    if kind in ("cap", "capf"):
        p = f"{STAGE}/{CFG['out']}/logs/{tag}.log"
        done_marker, fail_marker = "BATCH SUMMARY", "Traceback (most recent call last)"
    else:
        p = f"{STAGE}/_tko_capture/out/snap_mf/{tag}/out/logs/{tag}.log"
        done_marker, fail_marker = "[rr] DONE attempt", "Traceback (most recent call last)"
    r = sh("n1", f'if [ -f "{p}" ]; then echo AGE=$(( $(date +%s) - $(stat -c %Y "{p}") )); '
                 f'grep -c "{done_marker}" "{p}" || true; grep -c "{fail_marker}" "{p}" || true; '
                 f'else echo MISSING; fi')
    lines = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    if not lines or lines[0] == "MISSING":
        return "pending", p, None, ""
    age = int(lines[0].split("=")[1]) if lines[0].startswith("AGE=") else None
    ndone = int(lines[1]) if len(lines) > 1 and lines[1].isdigit() else 0
    nfail = int(lines[2]) if len(lines) > 2 and lines[2].isdigit() else 0
    if ndone:
        return "done", p, age, done_marker
    if nfail and age is not None and age > 120:
        return "failed", p, age, fail_marker
    return "running", p, age, ""


state = json.load(open(STATE)) if os.path.exists(STATE) else {}
if phase in ("cap", "capf"):
    todo = [c[7] for c in CAP if c[7] not in state or state[c[7]].get("status") not in ("done",)]
    jobs = {c[7]: c for c in CAP}
else:
    todo = [s for s in RR if s not in state or state[s].get("status") not in ("done",)]
    jobs = {s: s for s in RR}

active = {}          # tag -> (node, gpu, t0)
# adopt lanes a previous invocation already launched (never start a duplicate:
# two processes writing the same npz would corrupt the run)
for _tag, _st in list(state.items()):
    if _st.get("status") == "running" and _st.get("node") and _st.get("gpu") is not None:
        _s, _p, _age, _mk = log_state(phase, _tag)
        if _s == "running":
            active[_tag] = (_st["node"], int(_st["gpu"]), time.time())
            todo = [t for t in todo if t != _tag]
            print(f"adopt running {_tag} on {_st['node']}:gpu{_st['gpu']} (log age {_age}s)", flush=True)
while todo or active:
    free = gpu_free()
    # refresh the status of everything in flight
    for tag in list(active):
        node, gpu, t0 = active[tag]
        st, p, age, mk = log_state(phase, tag)
        if st in ("done", "failed"):
            state[tag] = {"status": st, "node": node, "gpu": gpu, "log": p,
                          "wall_s": round(time.time() - t0, 1), "age_s": age}
            print(f"[{time.strftime('%H:%M:%S')}] {tag} -> {st} on {node}:gpu{gpu} "
                  f"({state[tag]['wall_s']}s)", flush=True)
            active.pop(tag)
        elif age is not None and age > 900 and st != "done":
            print(f"[{time.strftime('%H:%M:%S')}] {tag} STALLED (log age {age}s) on {node}:gpu{gpu}",
                  flush=True)
            state[tag] = {"status": "stalled", "node": node, "gpu": gpu, "log": p}
            active.pop(tag)
            todo.append(tag)
    json.dump(state, open(STATE, "w"), indent=1)
    # launch while there is a free gated GPU and something to run
    launched = True
    while launched and todo and len(active) < MAXP:
        launched = False
        used = {(n, g) for n, g, _ in active.values()}
        for node in ("n2", "n1"):
            for gpu, mib in sorted(((g, m) for g, m in (free.get(node) or {}).items()
                                    if isinstance(g, int))):
                if not isinstance(gpu, int) or mib < GATE_MIB:
                    continue
                if (node, gpu) in used or gpu in free[node].get("_busy", set()):
                    continue
                tag = todo.pop(0)
                if phase in ("cap", "capf"):
                    c = jobs[tag]
                    cmd = (f"{CFG['env']}bash {BIN}/launch_capture_mf.sh {gpu} {c[0]} {c[1]} {c[2]} "
                           f"{c[3]} {c[4]} {c[5]} {c[6]} {tag}")
                else:
                    cmd = f"bash {BIN}/launch_snap_rr_mf.sh {gpu} {tag}"
                r = sh(node, cmd, timeout=90)
                if r.returncode != 0:
                    print(f"launch failed {tag} on {node}:{gpu}: {r.stderr[:200]}", flush=True)
                    todo.insert(0, tag)
                    continue
                active[tag] = (node, gpu, time.time())
                state[tag] = {"status": "running", "node": node, "gpu": gpu,
                              "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
                print(f"[{time.strftime('%H:%M:%S')}] launch {tag} -> {node}:gpu{gpu} "
                      f"({mib} MiB free)", flush=True)
                launched = True
                break
            if launched:
                break
    if todo and not active:
        print(f"[{time.strftime('%H:%M:%S')}] no gated GPU free ({GATE_MIB} MiB); waiting 60s "
              f"for {todo[:2]}", flush=True)
    json.dump(state, open(STATE, "w"), indent=1)
    if todo or active:
        time.sleep(30)
print(json.dumps({k: v.get("status") for k, v in state.items()}, indent=1))
