#!/usr/bin/env bash
set -euo pipefail
umask 022
local_base=/media/star/Work/Sim
remote_base=/mnt/public/hhx/Sim
stage=.delivery-20261201-stage
work="$local_base/$stage"
host=root@113.56.214.18
options=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=9 -o ServerAliveInterval=12 -o ServerAliveCountMax=2)
remote=(ssh -T "${options[@]}" -p 41275 "$host")
verify="$work/tools/publish_delivery.py"
mkdir -p -- "$work/checks"
exec 9>"$work/checks/takeover-sync.lock"
flock -n 9
if [[ ! -e $local_base/delivery_20261201 ]]; then
    if [[ ! -f $work/bundle/TAKEOVER_SHA256SUMS ]]; then
        python3 -Bu "$verify" seal "$local_base"
    fi
    local_root="$work/bundle"
else
    local_root="$local_base/delivery_20261201"
fi
read -r sha _ < <(sha256sum -- "$local_root/TAKEOVER_SHA256SUMS")
[[ $sha =~ ^[0-9a-f]{64}$ ]]
python3 -Bu "$verify" verify "$local_base" --expected "$sha" >"$work/checks/takeover-local.staged.json"
"${remote[@]}" 'bash -s' -- "$remote_base" "$stage" <<'REMOTE'
set -euo pipefail
umask 022
base=$1
stage=$2
[[ $(realpath -e -- "$base") == "$base" && ! -L $base/$stage && ! -L $base/$stage/bundle && ! -L $base/$stage/tools ]]
mkdir -p -- "$base/$stage/tools" "$base/$stage/bundle"
REMOTE
scp -q "${options[@]}" -P 41275 "$verify" "$work/tools/prestage_human_video.py" "$host:$remote_base/$stage/tools/"
if ! "${remote[@]}" "test -d '$remote_base/delivery_20261201'"; then
    python3 -Bu - "$local_root" "$host:$remote_base/$stage/bundle/" "$work/checks/human-video-files.txt" <<'PY'
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
remote = sys.argv[2]
manifest = root / 'TAKEOVER_SHA256SUMS'
paths = ['TAKEOVER_SHA256SUMS']
local_a100_videos = []
for line in manifest.read_text().splitlines():
    name = line.split('  ', 1)[1]
    if name.startswith('arm4/human/') and name.endswith('.mp4') and '/videos/' in name:
        local_a100_videos.append(line)
    else:
        paths.append(name)
Path(sys.argv[3]).write_text('\n'.join(local_a100_videos) + '\n', encoding='utf-8')
files = sorted(paths, key=lambda path: (root / path).stat().st_size, reverse=True)
lanes = [[] for _ in range(5)]
bytes_per_lane = [0] * len(lanes)
for name in files:
    lane = min(range(len(lanes)), key=bytes_per_lane.__getitem__)
    lanes[lane].append(name)
    bytes_per_lane[lane] += (root / name).stat().st_size
ssh = ('ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=9 '
       '-o ServerAliveInterval=12 -o ServerAliveCountMax=2 -p 41275')


def transfer(lane):
    cmd = ['rsync', '-rt', '--checksum', '--partial-dir=.rsync-partial', '--timeout=180', '-s', '--from0',
           '--files-from=-', '--chmod=D755,F644', '-e', ssh, str(root) + '/', remote]
    payload = b''.join(name.encode() + b'\0' for name in lane)
    subprocess.run(cmd, input=payload, check=True)
    print(f'Transferred {len(lane)} sealed files', flush=True)


with ThreadPoolExecutor(max_workers=len(lanes)) as workers:
    list(workers.map(transfer, lanes))
PY
    "${remote[@]}" "python3 -Bu '$remote_base/$stage/tools/prestage_human_video.py'" <"$work/checks/human-video-files.txt"
fi
"${remote[@]}" "python3 -Bu '$remote_base/$stage/tools/publish_delivery.py' publish '$remote_base' --expected '$sha'" >"$work/checks/takeover-a100.published.json"
python3 -Bu "$verify" publish "$local_base" --expected "$sha" >"$work/checks/takeover-local.published.json"
cmp -- "$work/checks/takeover-a100.published.json" "$work/checks/takeover-local.published.json"
python3 -Bu - "$work/checks/takeover-local.published.json" <<'PY'
from pathlib import Path
import sys
print(Path(sys.argv[1]).read_text(), end='')
PY
