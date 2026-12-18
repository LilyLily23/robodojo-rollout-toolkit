"""Verify a Slurm replay input and close a complete output with a receipt."""

from hashlib import file_digest
import json
from pathlib import Path
import re
import sys


def digest(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def setup(entry_path, run, profile, logs):
    entry = json.loads(entry_path.read_bytes())
    key, task, selector, layout, t = (entry[name] for name in ('id', 'task', 'selector', 'layout', 't'))
    if not re.fullmatch(r'[a-f0-9]{64}', key) or not re.fullmatch(r'[a-z0-9_]+', task):
        raise ValueError('Malformed source identity or task')
    for path, sha in (('traj', 'source_traj_sha256'), ('objstate', 'source_objstate_sha256'),
                      ('npz', 'source_suffix_sha256')):
        if digest(entry[path]) != entry[sha]:
            raise ValueError(f'Input SHA-256 changed for {entry[path]}')
    values = (selector, layout, t, entry['traj'], entry['objstate'], entry['switch_step'])
    (logs / f'{key}.cells').write_text('\t'.join(map(str, values)) + '\n')
    (logs / f'{key}.manifest').write_text(json.dumps([entry]) + '\n')
    where = run / 'results' / profile / key
    print('\t'.join(map(str, (key, task, entry['L'], selector, int(task == 'pour_liquid_into_cup'), where))))


def close(out, root, key):
    children = list(root.glob('layout*/t*/rerender.json'))
    if len(children) != 1:
        raise FileNotFoundError(f'Expected one replay result under {root}, found {len(children)}')
    path = children[0]
    data = json.loads(path.read_bytes())
    if data['id'] != key or data['source_traj_sha256'] != key:
        raise ValueError(f'Mismatched source in {path}')
    if len(data['videos']) != 3 or not all((path.parent / name).is_file() and (path.parent / name).stat().st_size
                                           for name in data['videos']):
        raise ValueError(f'Missing videos in {path}')
    if data['real_verdict']['verdict'] not in ('pass', 'fail'):
        raise RuntimeError(f'Indeterminate task outcome in {path}')
    target = out / 'rerender.json'
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps({'id': key, 'result': str(path.relative_to(out)),
                               'real_success': data['real_success'], 'suffix_steps': data['suffix_steps']},
                               indent=2) + '\n')
    temp.replace(target)
    print(f'Closed {key} real_success={data["real_success"]} actions={data["suffix_steps"]}', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '--close':
        close(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
    else:
        setup(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
