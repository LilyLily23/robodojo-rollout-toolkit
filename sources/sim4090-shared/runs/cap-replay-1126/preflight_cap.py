"""Check the entire CAP queue with the runtime's own input reader before simulation."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

import objstate
from cap_replay import digest, load_entry


def inspect(path):
    try:
        entry, entry_sha, actions, boundaries = load_entry(path, objstate)
        return {'case': entry['case'], 'task': entry['task'], 'entry_sha256': entry_sha,
                'native_actions': len(actions), 'restore_boundaries': list(boundaries), 'ready': True}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {'case': path.stem, 'ready': False, 'error': f'{type(exc).__name__}: {exc}'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('queue', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    q = args.queue.resolve(strict=True)
    manifest = json.loads((q/'queue.json').read_bytes())
    paths = sorted(p for p in q.glob('*.json') if re.fullmatch(r'clean[12]_[a-z_]+_s[0-9]+_l[0-9]+', p.stem))
    if not all(digest(path) == manifest['files'][path.name] for path in paths) or len(paths) != manifest['inputs']:
        raise ValueError('CAP queue changed before CPU readback')
    with ThreadPoolExecutor(max_workers=2) as pool:
        result = list(pool.map(inspect, paths))
    counts = Counter(row['task'] for row in result if row['ready'])
    errors = [row for row in result if not row['ready']]
    doc = {'ready': len(result) - len(errors), 'failure_count': len(errors), 'tasks': dict(counts),
           'native_actions': sum(row['native_actions'] for row in result if row['ready']),
           'restore_boundaries': sum(len(row['restore_boundaries']) for row in result if row['ready']),
           'queue_manifest_sha256': digest(q/'queue.json'), 'runtime': str(Path(__file__).resolve().parent), 'rows': result}
    output = args.output.absolute()
    staged = output.with_name(output.name + '.incoming')
    if staged.resolve() != staged or output.resolve() != output:
        raise ValueError('Unexpected preflight output path')
    staged.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + '\n')
    staged.replace(output)
    print(json.dumps({key: value for key, value in doc.items() if key != 'rows'}, ensure_ascii=False))
    if errors:
        print(json.dumps(errors[:12], ensure_ascii=False))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
