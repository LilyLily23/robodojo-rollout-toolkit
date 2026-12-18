"""Report exact committed dense-replay coverage and the missing Slurm shards."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import stat


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('runtime', type=Path)
    parser.add_argument('--shards', type=int, default=64)
    parser.add_argument('--final', type=Path)
    args = parser.parse_args()
    plan = (args.runtime/'replay_plan.jsonl').read_bytes()
    digest = sha256(plan).hexdigest()
    totals = {name: Counter() for name in ('round-03', 'round-04')}
    missing = Counter()
    pending = []
    stage = args.runtime/'staging'
    final = bool(args.final and args.final.is_dir())
    if final:
        if stage.exists():
            raise RuntimeError('Both staging and publication exist')
        stage = args.final
    if not stage.is_dir():
        raise FileNotFoundError(stage)
    for index, line in enumerate(plan.splitlines()):
        row = json.loads(line)
        episode = stage/row['id']
        report = totals[row['id'].split('/', 1)[0]]
        report.update(expected_episodes=1, expected_points=len(row['added_steps']))
        receipt = episode/'receipt.json'
        if not receipt.is_file():
            missing[index % args.shards] += 1
            continue
        meta = json.loads(receipt.read_bytes())
        archive = (episode/'arrays.npz').lstat()
        if (meta['id'] != row['id'] or meta['plan_sha256'] != digest or meta['steps'] != row['added_steps']
                or not stat.S_ISREG(archive.st_mode) or archive.st_size != meta['bytes']):
            raise ValueError(f'Invalid receipt/archive identity {episode}')
        report.update(completed_episodes=1, completed_points=len(meta['steps']), bytes=meta['bytes'],
                      anchor_tokens_exact=meta['state_anchor_tokens_exact'],
                      anchor_tokens_total=meta['state_anchor_tokens_total'])
    if not final:
        pending = sorted(p.relative_to(stage).as_posix() for p in stage.glob('round-*/*/selector*/.pending-*'))
    print(json.dumps({'checked_at':datetime.now().astimezone().isoformat(), 'plan_sha256':digest,
                      'published':final, 'rounds':totals, 'missing_by_shard':dict(sorted(missing.items())),
                      'temporary_episodes':pending}, sort_keys=True))


if __name__ == '__main__':
    main()
