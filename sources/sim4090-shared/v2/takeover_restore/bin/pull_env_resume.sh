#!/bin/bash
# Resumable env staging: A100 -> node2 shared fs at the IDENTICAL absolute path
# /mnt/public/hhx/miniconda3, so `conda activate wallx` needs no rewrite.
#
# The whole base is 100 GB, but only ~0.4 GB once pkgs/ and the other envs are
# excluded; envs/wallx is 9.5 GB. So we copy base-minus-(pkgs,envs) + envs/wallx.
#
# Resumability: instead of one giant tar stream, every top-level entry is copied
# in its own stream and stamped on success. A dropped connection only costs that
# one entry, and re-running the script skips everything already stamped.
#   nohup /mnt/public/hhx/Sim/v2/takeover_restore/bin/pull_env_resume.sh &
set -u
R=/mnt/public/hhx/Sim/v2/takeover_restore
BASE=/mnt/public/hhx/miniconda3
STAMPS=$R/logs/env_stamps
LOG=$R/logs/pull_env_resume.log
A100="ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=8 -p 41275 root@113.56.214.18"
mkdir -p "$BASE/envs" "$STAMPS" "$(dirname "$LOG")"
exec >>"$LOG" 2>&1

echo "=== env resume start $(date +%H:%M:%S) ==="

copy_entry() {           # $1 = parent dir on A100, $2 = entry name, $3 = stamp key
  local parent="$1" entry="$2" key="$3" dest="$4"
  if [ -f "$STAMPS/$key.ok" ]; then return 0; fi
  local try
  for try in 1 2 3 4 5; do
    echo "$(date +%H:%M:%S) [$key] attempt $try"
    $A100 "tar -C $parent -cf - $entry" | tar -C "$dest" -xf - && {
      touch "$STAMPS/$key.ok"; echo "$(date +%H:%M:%S) [$key] OK"; return 0; }
    sleep 3
  done
  echo "$(date +%H:%M:%S) [$key] FAILED after 5 attempts"
  return 1
}

# 1) conda base, everything except pkgs/ and envs/ (conda activate needs bin/,
#    etc/profile.d/conda.sh, lib/, conda-meta/, _conda/).
for e in $($A100 "ls -A $BASE" 2>/dev/null); do
  case "$e" in
    envs|pkgs) echo "skip base/$e"; continue ;;
  esac
  copy_entry "$BASE" "$e" "base_$e" "$BASE"
done

# 2) envs/wallx, one top-level entry at a time
for e in $($A100 "ls -A $BASE/envs/wallx" 2>/dev/null); do
  copy_entry "$BASE/envs/wallx" "$e" "wallx_$e" "$BASE/envs/wallx"
done

echo "=== env resume end $(date +%H:%M:%S) ==="
du -sh "$BASE" "$BASE/envs/wallx" 2>/dev/null
echo "stamps ok: $(ls $STAMPS/*.ok 2>/dev/null | wc -l)"
