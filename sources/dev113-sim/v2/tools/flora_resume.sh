#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# flora_resume.sh — crash-proof, resumable FLORA launcher.
#
# FLORA's dense-reward shards die on the first corrupt mp4 (PyAV raises
# InvalidDataError mid-decode; ffprobe/ffmpeg exit codes do NOT catch it).
# This wrapper:
#   1. drops cells already scored (reads every previous <tag>_s<i>.out*.jsonl),
#   2. full-decode validates every remaining video: decoded frames vs the frame
#      count declared in the mp4 moov atom,
#   3. drops a whole cell if ANY of its 3 camera videos is bad,
#   4. writes filtered jobs per shard + bad_videos/bad_cells/quarantine lists,
#   5. launches one run_full.sh per GPU shard (new output file per attempt,
#      never truncating previous results), and with --wait merges afterwards.
#
# Re-running the SAME command after a crash resumes automatically.
# ---------------------------------------------------------------------------
set -euo pipefail

TAG=""
OUTDIR=""
GPUS=""
REPORT=""
WORKERS=32
MINAGE=0
UTIL=0.72
DO_VALIDATE=1
DO_LAUNCH=1
DRY_RUN=0
WAIT=0
MERGE=1
PY="${PY:-/root/flora_work/flora-venv/bin/python}"
VALIDATE_PY="${VALIDATE_PY:-/mnt/public/hhx/Sim/v2/tools/validate_videos.py}"
FLORA_WORK="${FLORA_WORK:-/root/flora_work}"
RUN_SH="${RUN_SH:-/root/flora_work/run_full.sh}"
SHARDS=()

die() { echo "flora_resume: ERROR: $*" >&2; exit 1; }

usage() {
  cat >&2 <<'USAGE'
usage: flora_resume.sh --tag TAG --gpus 0,1,2,3 --shard JOBS[:DONE[,DONE2]] [...] [options]

Full-decode validates every remaining video, drops cells that have any corrupt
camera video, then launches one run_full.sh per GPU shard. Re-running the same
command after a crash resumes automatically (previous <out-dir>/<tag>_s<i>.out*.jsonl
are treated as done).

required:
  --tag NAME           run tag; per-shard files are <out-dir>/<tag>_s<i>.*
  --gpus LIST          comma separated GPUs, one per --shard (same order)
  --shard JOBS[:DONE]  repeatable. JOBS = shard jobs jsonl.
                       DONE = optional existing partial results jsonl
                       (comma-separate several: JOBS:a.jsonl,b.jsonl)

options:
  --out-dir DIR        default /root/flora_work/resume_<tag> (must be under /root/flora_work)
  --report FILE        reuse an existing validate report instead of decoding again
  --workers N          validator parallel decoders (default 32)
  --min-age SEC        validator skips files modified in the last SEC seconds (default 0)
  --util F             GPU memory utilization for run_full.sh (default 0.72)
  --no-validate        skip bad-video filtering (plain resume)
  --no-launch          validate + write filtered jobs, do not start FLORA
  --dry-run            same as --no-launch, print launch commands
  --wait               wait for shards; then merge out*.jsonl -> merged.jsonl
  --no-merge           with --wait: do not merge
  --python PATH        default /root/flora_work/flora-venv/bin/python
  --validate-py PATH   default /mnt/public/hhx/Sim/v2/tools/validate_videos.py
  --flora-work DIR     default /root/flora_work
  --run-sh PATH        default <flora-work>/run_full.sh
  -h, --help

per-shard outputs in --out-dir:
  <tag>_s<i>.jobs.jsonl    filtered jobs (only cells that are safe to score)
  <tag>_s<i>.out.jsonl     FLORA results (first attempt; later attempts get a timestamp)
  <tag>_s<i>.merged.jsonl  all attempts merged (written by --wait)
  bad_videos.txt           every corrupt video found by the full-decode check
  bad_cells.txt            cell ids to skip (any of 3 cameras bad => whole cell)
  quarantine.tsv           shard / cell_id / which videos were bad
  summary.json             counts per shard
  logs/                    validate.log + run_s<i>.log
USAGE
  exit 0
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag)          TAG="${2:?}"; shift 2 ;;
    --out-dir)      OUTDIR="${2:?}"; shift 2 ;;
    --gpus)         GPUS="${2:?}"; shift 2 ;;
    --shard)        SHARDS+=("${2:?}"); shift 2 ;;
    --report)       REPORT="${2:?}"; shift 2 ;;
    --workers)      WORKERS="${2:?}"; shift 2 ;;
    --min-age)      MINAGE="${2:?}"; shift 2 ;;
    --util)         UTIL="${2:?}"; shift 2 ;;
    --python)       PY="${2:?}"; shift 2 ;;
    --validate-py)  VALIDATE_PY="${2:?}"; shift 2 ;;
    --flora-work)   FLORA_WORK="${2:?}"; RUN_SH="${FLORA_WORK}/run_full.sh"; shift 2 ;;
    --run-sh)       RUN_SH="${2:?}"; shift 2 ;;
    --no-validate)  DO_VALIDATE=0; shift ;;
    --no-launch)    DO_LAUNCH=0; shift ;;
    --dry-run)      DO_LAUNCH=0; DRY_RUN=1; shift ;;
    --wait)         WAIT=1; shift ;;
    --no-merge)     MERGE=0; shift ;;
    -h|--help)      usage ;;
    *) die "unknown argument: $1 (try --help)" ;;
  esac
done

[[ -n "$TAG" ]] || die "--tag is required"
[[ ${#SHARDS[@]} -gt 0 ]] || die "at least one --shard JOBS[:DONE] is required"
[[ -n "$GPUS" ]] || die "--gpus is required"
[[ -n "$OUTDIR" ]] || OUTDIR="${FLORA_WORK}/resume_${TAG}"
[[ -f "$VALIDATE_PY" ]] || die "validator not found: $VALIDATE_PY"
[[ -f "$RUN_SH" ]] || die "run_full.sh not found: $RUN_SH"
[[ -x "$PY" ]] || die "python not found: $PY"

OUTDIR="$(readlink -f "$OUTDIR")"
FLORA_WORK="$(readlink -f "$FLORA_WORK")"
[[ "$OUTDIR" == "$FLORA_WORK"/* ]] || die "--out-dir must be under $FLORA_WORK (got $OUTDIR)"

IFS=',' read -r -a GPU_ARR <<< "$GPUS"
[[ ${#GPU_ARR[@]} -eq ${#SHARDS[@]} ]] || \
  die "got ${#SHARDS[@]} --shard but ${#GPU_ARR[@]} --gpus; give one GPU per shard"

mkdir -p "$OUTDIR/logs"
exec 9>"$OUTDIR/.lock"
flock -n 9 || die "another flora_resume is already running for $OUTDIR (lock: $OUTDIR/.lock)"

RUNID="$(date +%Y%m%d_%H%M%S)"
MANIFEST="$OUTDIR/.manifest.tsv"
: > "$MANIFEST"
for i in "${!SHARDS[@]}"; do
  spec="${SHARDS[$i]}"
  jobs="${spec%%:*}"; dones=""
  if [[ "$spec" == *:* ]]; then dones="${spec#*:}"; fi
  [[ -f "$jobs" ]] || die "jobs file not found: $jobs"
  jobs="$(readlink -f "$jobs")"
  printf '%s\t%s\t%s\n' "$i" "$jobs" "$dones" >> "$MANIFEST"
done

MANIFEST="$MANIFEST" TAG="$TAG" OUTDIR="$OUTDIR" OUT_REL="$(basename "$OUTDIR")" \
REPORT="$REPORT" WORKERS="$WORKERS" MINAGE="$MINAGE" DO_VALIDATE="$DO_VALIDATE" \
RUNID="$RUNID" FLORA_WORK="$FLORA_WORK" PY="$PY" VALIDATE_PY="$VALIDATE_PY" \
"$PY" - <<'PYEOF'
import glob, json, os, subprocess, sys, time

M        = os.environ["MANIFEST"]
TAG      = os.environ["TAG"]
OUTDIR   = os.environ["OUTDIR"]
REPORT   = os.environ["REPORT"]
WORKERS  = os.environ["WORKERS"]
MINAGE   = os.environ["MINAGE"]
DO_VALID = os.environ["DO_VALIDATE"] == "1"
RUNID    = os.environ["RUNID"]
FLW      = os.environ["FLORA_WORK"]
PY       = os.environ["PY"]
VALID_PY = os.environ["VALIDATE_PY"]

def log(m): print(f"[flora_resume] {m}", flush=True)

def load_jobs(path):
    out = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                log(f"WARN: unparsable line in {path}: {exc}")
    return out

def ids_in(path):
    ids = set()
    if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
        return ids
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("id") is not None:
                ids.add(str(rec["id"]))
    return ids

def rel(path):
    return os.path.relpath(path, FLW)

shards = []
with open(M) as fh:
    for line in fh:
        shard, jobs, dones = line.rstrip("\n").split("\t")
        shards.append(dict(shard=int(shard), jobs=jobs, n_dropped=0,
                           done_files=[d for d in dones.split(",") if d]))

# ---- 1. resume bookkeeping -------------------------------------------------
remaining_all = []
for s in shards:
    i = s["shard"]
    jobs = load_jobs(s["jobs"])
    s["n_jobs"] = len(jobs)
    done = set()
    for d in s["done_files"]:
        if not os.path.isabs(d):
            d = os.path.join(os.path.dirname(s["jobs"]), d)
        if os.path.exists(d):
            done |= ids_in(d)
        else:
            log(f"WARN: done file not found, ignoring: {d}")
    # every previous attempt's output for this shard counts as done too
    prev = sorted(glob.glob(os.path.join(OUTDIR, f"{TAG}_s{i}.out*.jsonl")))
    for p in prev:
        done |= ids_in(p)
    s["done_files_resolved"] = prev
    s["n_done"] = sum(1 for j in jobs if str(j.get("id")) in done)
    s["remaining"] = [j for j in jobs if str(j.get("id")) not in done]
    s["n_remaining"] = len(s["remaining"])
    remaining_all.extend(s["remaining"])

log(f"{len(shards)} shards  jobs={sum(s['n_jobs'] for s in shards)}  "
    f"already_done={sum(s['n_done'] for s in shards)}  remaining={len(remaining_all)}")

summary_base = dict(tag=TAG, out_dir=OUTDIR, runid=RUNID,
                    n_shards=len(shards), n_jobs=sum(s["n_jobs"] for s in shards),
                    n_done=sum(s["n_done"] for s in shards))

if not remaining_all:
    log("nothing to do: every job is already scored")
    for s in shards:
        s.update(n_dropped=0, n_launch=0, jobs_out=None, out=None)
    json.dump(dict(summary_base, n_remaining=0, n_bad_videos=0,
                   n_quarantined_cells=0, n_will_run=0,
                   report=None, shards=shards),
              open(os.path.join(OUTDIR, "summary.json"), "w"), ensure_ascii=False, indent=2)
    sys.exit(2)

# ---- 2. validate every remaining cell (one shared pass) --------------------
bad_paths, report_path = set(), (REPORT or None)
if report_path and not os.path.exists(report_path):
    log(f"WARN: --report {report_path} missing; re-running the validator")
    report_path = None

if DO_VALID:
    union = os.path.join(OUTDIR, ".validate_input.jsonl")
    with open(union, "w", encoding="utf-8") as fh:
        for j in remaining_all:
            fh.write(json.dumps(j, ensure_ascii=False) + "\n")
    if report_path is None:
        report_path = os.path.join(OUTDIR, f"validate_{TAG}_{RUNID}.json")
        cmd = [PY, VALID_PY, "--jobs", union, "--out", report_path,
               "--workers", WORKERS, "--min-age", MINAGE]
        log(f"full-decode validating {len(remaining_all)} remaining cells ...")
        vlog = os.path.join(OUTDIR, "logs", "validate.log")
        t0 = time.time()
        with open(vlog, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
        log(f"validator exit={proc.returncode} ({time.time()-t0:.0f}s) log={vlog}")
        if proc.returncode not in (0, 2):
            log("FATAL: validator failed; see " + vlog); sys.exit(1)
    else:
        log(f"reusing validation report: {report_path}")
    rep = json.load(open(report_path, encoding="utf-8"))
    bad_paths = {r["path"] for r in rep.get("bad", [])}
    log(f"validation: files={rep.get('n_files')} bad={rep.get('n_bad')} "
        f"missing={rep.get('n_missing')} elapsed={rep.get('elapsed_s')}s")
    with open(os.path.join(OUTDIR, "bad_videos.txt"), "w", encoding="utf-8") as fh:
        for p in sorted(bad_paths):
            fh.write(p + "\n")
else:
    log("WARN: --no-validate: bad-video filtering disabled")

# ---- 3. per-shard filter (any bad camera => drop the whole cell) -----------
bad_ids, quar, launch = [], [], []
for s in shards:
    keep = []
    for job in s["remaining"]:
        hits = [v for v in (job.get("videos") or []) if isinstance(v, str) and v in bad_paths]
        if hits:
            s["n_dropped"] += 1
            bad_ids.append(str(job.get("id")))
            quar.append((s["shard"], str(job.get("id")), ";".join(hits)))
        else:
            keep.append(job)
    jobs_out = os.path.join(OUTDIR, f"{TAG}_s{s['shard']}.jobs.jsonl")
    with open(jobs_out, "w", encoding="utf-8") as fh:
        for job in keep:
            fh.write(json.dumps(job, ensure_ascii=False) + "\n")
    first = os.path.join(OUTDIR, f"{TAG}_s{s['shard']}.out.jsonl")
    out = first if not os.path.exists(first) else \
          os.path.join(OUTDIR, f"{TAG}_s{s['shard']}.out.{RUNID}.jsonl")
    s.update(jobs_out=jobs_out, out=out, n_launch=len(keep))
    if keep:
        launch.append((s["shard"], jobs_out, out, len(keep)))

with open(os.path.join(OUTDIR, "bad_cells.txt"), "w", encoding="utf-8") as fh:
    for i in sorted(set(bad_ids)):
        fh.write(i + "\n")
with open(os.path.join(OUTDIR, "quarantine.tsv"), "w", encoding="utf-8") as fh:
    fh.write("shard\tcell_id\tbad_videos\n")
    for shard, cid, hits in quar:
        fh.write(f"{shard}\t{cid}\t{hits}\n")

log(f"quarantined cells={len(quar)} (bad videos={len(bad_paths)}) -> "
    f"{OUTDIR}/bad_cells.txt {OUTDIR}/quarantine.tsv")
for s in shards:
    log(f"  shard {s['shard']}: jobs={s['n_jobs']} done={s['n_done']} "
        f"remaining={s['n_remaining']} dropped={s['n_dropped']} will_run={s['n_launch']}")

with open(os.path.join(OUTDIR, "launch.tsv"), "w", encoding="utf-8") as fh:
    for shard, jobs_out, out, n in launch:
        fh.write("\t".join([str(shard), rel(jobs_out), rel(out), str(n)]) + "\n")

summary = dict(summary_base, n_remaining=len(remaining_all),
               n_bad_videos=len(bad_paths), n_quarantined_cells=len(quar),
               n_will_run=sum(s["n_launch"] for s in shards),
               report=report_path,
               shards=[{k: s.get(k) for k in ("shard", "n_jobs", "n_done", "n_remaining",
                                              "n_dropped", "n_launch", "jobs_out", "out")}
                       for s in shards])
json.dump(summary, open(os.path.join(OUTDIR, "summary.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
PYEOF

echo
echo "=== summary ($OUTDIR/summary.json) ==="
"$PY" -c 'import json,sys;d=json.load(open(sys.argv[1]));print(json.dumps(d,ensure_ascii=False,indent=2))' "$OUTDIR/summary.json"
echo
echo "=== quarantined (bad) cells ==="
if [[ -s "$OUTDIR/quarantine.tsv" ]]; then
  { column -t -s$'\t' "$OUTDIR/quarantine.tsv" 2>/dev/null || cat "$OUTDIR/quarantine.tsv"; }
else echo "(none)"; fi

N_WILL_RUN=0
[[ -f "$OUTDIR/launch.tsv" ]] && N_WILL_RUN=$(wc -l < "$OUTDIR/launch.tsv")

if [[ "$DO_LAUNCH" -eq 0 ]]; then
  echo
  echo "--- not launching (--dry-run/--no-launch). Would run: ---"
  while IFS=$'\t' read -r shard jobs_rel out_rel n; do
    echo "CUDA_VISIBLE_DEVICES=${GPU_ARR[$shard]} $RUN_SH ${GPU_ARR[$shard]} $jobs_rel $out_rel $UTIL   # ${n} cells"
  done < "$OUTDIR/launch.tsv"
  exit 0
fi
[[ "$N_WILL_RUN" -gt 0 ]] || { echo "nothing to launch"; exit 2; }

echo
echo "=== launching $N_WILL_RUN shard(s) ==="
PIDS=()
while IFS=$'\t' read -r shard jobs_rel out_rel n; do
  gpu="${GPU_ARR[$shard]}"
  logf="$OUTDIR/logs/run_s${shard}.log"
  echo "  shard $shard: gpu=$gpu cells=$n jobs=$jobs_rel out=$out_rel log=$logf"
  nohup "$RUN_SH" "$gpu" "$jobs_rel" "$out_rel" "$UTIL" >"$logf" 2>&1 &
  PIDS+=($!)
done < "$OUTDIR/launch.tsv"
echo "launched pids: ${PIDS[*]}"
echo "rerun the same command to resume unfinished shards."

if [[ "$WAIT" -eq 1 ]]; then
  rc=0
  for pid in "${PIDS[@]}"; do wait "$pid" || rc=1; done
  echo "all shards finished (rc=$rc)"
  if [[ "$MERGE" -eq 1 ]]; then
    while IFS=$'\t' read -r shard _ _ _; do
      cat "$OUTDIR/${TAG}_s${shard}.out"*.jsonl > "$OUTDIR/${TAG}_s${shard}.merged.jsonl" 2>/dev/null || true
      echo "merged: $OUTDIR/${TAG}_s${shard}.merged.jsonl ($(wc -l < "$OUTDIR/${TAG}_s${shard}.merged.jsonl") records)"
    done < "$OUTDIR/launch.tsv"
  fi
  exit $rc
fi
exit 0
