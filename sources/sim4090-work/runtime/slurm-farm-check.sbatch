#!/usr/bin/env bash
#SBATCH --job-name=rd-pi05-farm-check
#SBATCH --gres=shard:16
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=00:18:00

set -euo pipefail
out=${1:?Pass an isolated output directory}
task=${2:?Pass the RoboDojo task}
layout=${3:?Pass the layout index}
work=$HOME/Projects/Sim
port=${RD_POLICY_PORT:-6417}
if [[ -n $(ss -H -ltn "sport = :$port") ]]; then
    printf 'Port already in use: %s\n' "$port" >&2
    exit 2
fi
"$work/runtime/policy/policy.sh" pi05 serve "$task" "$port" > "$out/policy.log" 2>&1 &
policy_pid=$!
cleanup() {
    if kill -0 "$policy_pid" 2>/dev/null; then kill -TERM "$policy_pid"; fi
    wait "$policy_pid" 2>/dev/null || true
}
trap cleanup EXIT
start=$SECONDS
until ss -H -ltnp "sport = :$port" | awk -v expected="pid=$policy_pid," 'index($0,expected){ok=1} END{exit !ok}'; do
    kill -0 "$policy_pid" 2>/dev/null
    (( SECONDS-start < 240 ))
    sleep 3
done
printf 'PI05_LOCAL_READY pid=%s startup=%ss port=%s\n' "$policy_pid" "$((SECONDS-start))" "$port"
"$work/runtime/run-r1124.sh" farm --task "$task" --selector 0 --layouts "$layout" --server "$port" \
    --out "$out/farm" > "$out/driver.log" 2>&1
python3 - "$out" "$task" "$layout" <<'PY'
from pathlib import Path
import json
import subprocess
import sys

out, task, layout = sys.argv[1:]
root = Path(out) / 'farm' / task / 'selector0' / f'layout{layout}'
episode = json.loads((root / 'episode.json').read_text())
verdict = episode['real_verdict']['verdict']
assert verdict in {'pass', 'fail'} and episode['steps'] > 0
for name in ('traj.npz', 'objstate.npz'):
    assert (root / name).stat().st_size > 0
frames = []
for camera in ('head', 'left_wrist', 'right_wrist'):
    matches = list(root.glob(f'rollout_cam_{camera}_*.mp4'))
    assert len(matches) == 1 and matches[0].stat().st_size > 0
    checked = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                              'stream=codec_name,nb_frames', '-of', 'json', str(matches[0])],
                             capture_output=True, text=True, check=True)
    stream = json.loads(checked.stdout)['streams'][0]
    assert stream['codec_name'] == 'h264' and int(stream['nb_frames']) > 0
    frames.append(int(stream['nb_frames']))
print('PI05_RENDERED_FARM_OK', json.dumps({'episode': str(root), 'verdict': verdict, 'steps': episode['steps'],
      'rollout_wall_s': episode['wall_s'], 'video_frames': frames}))
PY
