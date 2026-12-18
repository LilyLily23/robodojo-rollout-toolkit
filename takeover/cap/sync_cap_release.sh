#!/usr/bin/env bash
set -euo pipefail
umask 022
repair=/media/star/Work/Sim/.delivery-20261126-stage/repair
cap="$repair/cap-replay"
local_base="$cap/release"
remote_base=/mnt/public/CAP-20261124/lerobot
remote_tools=/mnt/public/hhx/Sim/.delivery-20261126-stage/cap-publish-tools
edition=full_with_state_replay_20261126
staging=".$edition.incoming"
metadata="$cap/input/a100-metadata.json"
qa="$cap/collected/qa-terminal.jsonl"
remote=root@113.56.214.18
opts=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=9 -o ServerAliveInterval=12 -o ServerAliveCountMax=2)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

mkdir -p -- "$local_base"
[[ $(realpath -e -- "$local_base") == "$local_base" ]]
exec 9>"$local_base/.publish.lock"
flock -n 9
[[ -s $qa ]]
read -r inventory _ < <(sha256sum -- "$metadata")
[[ $inventory =~ ^[a-f0-9]{64}$ ]]
if [[ -d $local_base/$edition ]]; then
    source="$local_base/$edition"
else
    source="$local_base/$staging"
    if [[ ! -s $source/SHA256SUMS ]]; then
        if [[ -e $source ]]; then
            unused="$local_base/.aborted-$edition-$(date +%Y%m%dT%H%M%S%z)"
            [[ $(realpath -e -- "$source") == "$source" && $(realpath -m -- "$unused") == "$unused" && ! -e $unused ]]
            mv -T -- "$source" "$unused"
        fi
        nice -n 8 /home/star/miniconda3/envs/wallx/bin/python -Bu "$repair/cap-lineage-work/pack_cap_replay.py" \
            --metadata "$metadata" --parquet "$cap/input/a100-parquet" --entries "$cap/queue" --qa "$qa" \
            --replays "$cap/collected/results" --output "$source" --task-workers 4 \
            --reuse-closed-tasks "$cap/closed-task-package" \
            --published-results-root /shared/public/hehexie/Sim/runs/cap-replay-1126/production-results \
            --ffmpeg /home/star/miniconda3/envs/RoboDojo/bin/ffmpeg --ffprobe /home/star/miniconda3/envs/RoboDojo/bin/ffprobe
    fi
fi
read -r manifest _ < <(sha256sum -- "$source/SHA256SUMS")
[[ $manifest =~ ^[a-f0-9]{64}$ ]]
python3 -Bu "$cap/publish_cap.py" "$source" --inventory-sha "$inventory" --manifest-sha "$manifest"
ssh -T "${opts[@]}" -p 41275 "$remote" "test -d '$remote_base/full_with_state_v2' && mkdir -p -- '$remote_tools'"
scp -q "${opts[@]}" -P 41275 "$cap/publish_cap.py" "$cap/cap_verify_receipt.py" "$remote:$remote_tools/"
status=$(ssh -T "${opts[@]}" -p 41275 "$remote" 'bash -s' -- "$remote_base" "$edition" "$staging" <<'REMOTE'
set -euo pipefail
base=$1; edition=$2; staging=$3
[[ $(realpath -e -- "$base") == "$base" && -d $base/full_with_state_v2 ]]
[[ $(realpath -m -- "$base/$edition") == "$base/$edition" && $(realpath -m -- "$base/$staging") == "$base/$staging" ]]
if [[ -d $base/$edition ]]; then printf 'published\n'; else mkdir -p -- "$base/$staging"; printf 'incoming\n'; fi
REMOTE
)
case $status in
    incoming)
        python3 -Bu - "$source" "$remote:$remote_base/$staging/" <<'PY'
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

source = Path(sys.argv[1])
destination = sys.argv[2]
files = [source / 'SHA256SUMS']
files.extend(source / row.split('  ', 1)[1] for row in files[0].read_text().splitlines())
lanes = [[] for _ in range(min(4, len(files)))]
sizes = [0 for _ in lanes]
for path in sorted(files, key=lambda item: item.stat().st_size, reverse=True):
    lane = min(range(len(lanes)), key=sizes.__getitem__)
    lanes[lane].append(path.relative_to(source).as_posix())
    sizes[lane] += path.stat().st_size

ssh = ('ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=9 '
       '-o ServerAliveInterval=12 -o ServerAliveCountMax=2 -p 41275')

def transfer(paths):
    command = ['rsync', '-rt', '--recursive', '--checksum', '--partial-dir=.rsync-partial', '--timeout=180',
               '--chmod=D755,F644', '--files-from=-', '-e', ssh, f'{source}/', destination]
    subprocess.run(command, input=''.join(f'{path}\n' for path in paths), text=True, check=True)

with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
    list(pool.map(transfer, lanes))
PY
        ;;
    published) ;;
    *) printf 'Unexpected A100 staging response %s\n' "$status" >&2; exit 1 ;;
esac
ssh -T "${opts[@]}" -p 41275 "$remote" \
 "python3 -Bu '$remote_tools/publish_cap.py' '$remote_base/$staging' --inventory-sha '$inventory' --manifest-sha '$manifest' --publish" \
 >"$local_base/.a100-receipt.incoming"
python3 -Bu "$cap/publish_cap.py" "$local_base/$staging" --inventory-sha "$inventory" --manifest-sha "$manifest" --publish \
 >"$local_base/.workstation-receipt.incoming"
python3 -Bu - "$local_base" <<'PY'
from pathlib import Path
import json,sys
base=Path(sys.argv[1]); both={}
for host in ('a100','workstation'):
 source=base/f'.{host}-receipt.incoming'; target=base/f'{host}-receipt.json'
 assert source.resolve(strict=True)==source and target.resolve()==target
 both[host]=json.loads(source.read_bytes()); source.replace(target)
a,b=both.values(); assert all(a[k]==b[k] for k in ('sha256','source_cases','episodes','decisions','files','input_metadata_sha256'))
print(json.dumps(both, ensure_ascii=False))
PY
