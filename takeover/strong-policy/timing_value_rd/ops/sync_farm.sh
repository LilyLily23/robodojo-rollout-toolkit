#!/bin/bash
# sync_farm.sh -- keep farm/ + pilot/ identical on local and cluster (2026-10-28).
#
# Why: run_tcurve.sh v2 derives fleet-unique cell ownership from the seed
# universe. If the two machines disagree about which (selector, layout) seeds
# exist, some cells would be owned by a machine that cannot run them (lost) or
# double-run (wasted). Mirroring farm/ + pilot/ makes the seed universe equal.
#
# Direction policy: union first (pull cluster-only files), then local is
# authoritative (push everything so conflicting files are overwritten by the
# local copy; farm/ + pilot/ together are only ~550 MB).
#
# The cluster has no rsync, so this uses tar streams.
#
# Usage: sync_farm.sh [--pull-only|--push-only|--takeover]
set -uo pipefail

P=43905
H=root@guangdong-b-is.cloud.infini-ai.com
L=/media/star/Work/Sim/timing_value_rd
R=/mnt/public/hhx/Sim
LOG=$L/logs/sync_farm.log
mkdir -p "$L/logs"
log() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }

pull() {
  # Cell/dir-atomic union pull (2026-10-29 fix): the old file-level
  # `tar --skip-old-files` MERGED cluster files into existing local episode dirs
  # (e.g. added cluster best_of_3.json / attempt2 next to a local attempt1),
  # producing hybrid, self-inconsistent cells. Now we only pull whole
  # episode/cell directories that do not exist locally at all.
  log "pull cluster-only farm/pilot episode dirs (dir-atomic)"
  local tmp_missing=/tmp/rd_missing_$$.txt
  for kind in farm pilot; do
    ssh -p $P -o ConnectTimeout=15 "$H" \
      "cd $R/$kind 2>/dev/null && find . -mindepth 3 -maxdepth 3 -type d -name 'layout*'" 2>/dev/null > /tmp/rd_cluster_${kind}_dirs.txt
    : > "$tmp_missing"
    while read -r d; do
      [ -z "$d" ] && continue
      # only pull dirs that look complete on the cluster (episode.json present)
      if [ -d "$L/$kind/$d" ]; then continue; fi
      echo "$d" >> "$tmp_missing"
    done < /tmp/rd_cluster_${kind}_dirs.txt
    if [ -s "$tmp_missing" ]; then
      # filter to complete dirs (episode.json exists remotely)
      ssh -p $P "$H" "cd $R/$kind && while read -r d; do [ -f \"\$d/episode.json\" ] && echo \"\$d\"; done" < "$tmp_missing" > /tmp/rd_complete_${kind}.txt
      if [ -s /tmp/rd_complete_${kind}.txt ]; then
        ssh -p $P "$H" "cd $R/$kind && tar -cf - -T -" < /tmp/rd_complete_${kind}.txt | tar -C "$L/$kind" -xf -
        log "  $kind: pulled $(wc -l < /tmp/rd_complete_${kind}.txt) complete dirs"
      fi
    fi
  done
  rm -f "$tmp_missing"
}

push() {
  log "push local-authoritative farm/ pilot/ to cluster"
  tar -C "$L/farm" -cf - . | ssh -p $P "$H" "tar -C $R/farm -xf -" 2>/dev/null
  tar -C "$L/pilot" -cf - . | ssh -p $P "$H" "tar -C $R/pilot -xf -" 2>/dev/null
}

pull_takeover() {
  # Cluster takeover is a SEPARATE production tree. Pull it only as a read-only
  # mirror (cell-dir atomic, never into a local cell dir that already exists).
  local MIR=${TK_MIRROR:-$L/takeover_mirror}
  mkdir -p "$MIR"
  log "pull cluster takeover cell dirs into $MIR (dir-atomic)"
  ssh -p $P -o ConnectTimeout=15 "$H" \
    "cd $R/takeover 2>/dev/null && find . -mindepth 4 -maxdepth 4 -type d -name 't*'" 2>/dev/null > /tmp/rd_cluster_tk_cells.txt
  : > /tmp/rd_tk_missing.txt
  while read -r d; do
    [ -z "$d" ] && continue
    [ -d "$MIR/$d" ] && continue
    echo "$d" >> /tmp/rd_tk_missing.txt
  done < /tmp/rd_cluster_tk_cells.txt
  if [ -s /tmp/rd_tk_missing.txt ]; then
    ssh -p $P "$H" "cd $R/takeover && tar -cf - -T -" < /tmp/rd_tk_missing.txt | tar -C "$MIR" -xf -
    log "  takeover: pulled $(wc -l < /tmp/rd_tk_missing.txt) cell dirs into mirror"
  fi
}

push_scripts() {
  log "push scripts to cluster"
  tar -C "$L" -cf - run_tcurve.sh cell_queue.py takeover_rollout.py farm_rollout.py obs_shrink.py plot_tcurve.py 2>/dev/null \
    | ssh -p $P "$H" "tar -C $R -xf -" 2>/dev/null
  tar -C "$L/ops" -cf - . 2>/dev/null | ssh -p $P "$H" "mkdir -p $R/ops && tar -C $R/ops -xf -" 2>/dev/null
}

case "${1:-all}" in
  --pull-only) pull ;;
  --push-only) push ;;
  --takeover)  pull_takeover ;;
  --scripts)   push_scripts ;;
  all)         pull; push; push_scripts ;;
  *) echo "usage: $0 [--pull-only|--push-only|--takeover|--scripts]"; exit 2 ;;
esac

# summary
log "local  farm=$(find $L/farm -name episode.json | wc -l) pilot=$(find $L/pilot -name traj.npz | wc -l) takeover=$(find $L/takeover -name best_of_3.json | wc -l)"
F=$(ssh -p $P "$H" "find $R/farm -name episode.json | wc -l; find $R/takeover -name best_of_3.json | wc -l" 2>/dev/null | tr '\n' ' ')
log "cluster farm/takeover: $F"
