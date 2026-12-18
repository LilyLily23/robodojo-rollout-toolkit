"""Submit only verified unfinished CAP cases after a production array ends."""

import argparse
import fcntl
import json
from hashlib import sha256
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path('/shared/public/hehexie/Sim/runs/cap-replay-1126')
CASE = re.compile(r'clean[12]_[a-z_]+_s[0-9]+_l[0-9]+')


def submit(index):
    queue = ROOT / 'queue'
    manifest = json.loads((queue / 'queue.json').read_bytes())
    results = ROOT / 'production-results'
    root = ROOT / f'retry-production-{index:02d}'
    root.mkdir(mode=0o700, exist_ok=True)
    if root.resolve(strict=True) != root:
        raise ValueError('Unexpected CAP retry root')
    with (root / 'launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = root / 'slurm.json'
        if receipt.is_file():
            return json.loads(receipt.read_bytes())
        cases = []
        for name, expected in manifest['files'].items():
            case = Path(name).stem
            if not name.endswith('.json') or CASE.fullmatch(case) is None or (results / case / 'receipt.json').is_file():
                continue
            source = queue / name
            data = source.read_bytes()
            if sha256(data).hexdigest() != expected:
                raise ValueError(f'Original CAP retry source changed for {case}')
            target = root / name
            if target.resolve() != target:
                raise ValueError(f'Unexpected CAP retry input path {target}')
            if target.exists() and target.read_bytes() != data:
                raise ValueError(f'Previously prepared CAP retry input changed for {case}')
            if not target.exists():
                shutil.copyfile(source, target)
            cases.append(case)
        if not cases:
            return {'job': None, 'sources': []}
        groups = [cases[i:i + 4] for i in range(0, len(cases), 4)]
        for j, labels in enumerate(groups):
            (root / f'{j}.list').write_text(''.join(f'{key}\n' for key in labels))
        runtime = Path.home() / 'Projects/Sim/runtime/cap-replay-1126-v2'
        worker = ROOT / 'cap_production.sbatch'
        command = ['sbatch', '--parsable', '--gres=shard:3', '--export=ALL,CAP_RESULT_SET=production-results',
                   '--exclude=node5', '--time=01:15:00', '--mem=17G', f'--array=0-{len(groups)-1}%12',
                   '--job-name=cap-1126-retry',
                   f'--output={ROOT}/logs/%x-%A_%a.out', str(worker), str(runtime), str(root)]
        output = subprocess.check_output(command, text=True, timeout=45).strip().split(';', 1)[0]
        if re.fullmatch(r'\d+', output) is None:
            raise RuntimeError(f'Invalid Slurm submission receipt {output!r}')
        record = {'job': output, 'sources': cases}
        pending = receipt.with_suffix('.incoming')
        pending.write_text(json.dumps(record, indent=2) + '\n')
        pending.replace(receipt)
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round', type=int, choices=(1, 2))
    args = parser.parse_args()
    print(json.dumps(submit(args.round)))


if __name__ == '__main__':
    main()
