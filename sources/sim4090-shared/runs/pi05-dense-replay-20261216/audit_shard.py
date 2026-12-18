"""Independently verify selected complete staging shards without GPU access."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import stat

from check_arrays import audit
from worker import completed, read_plan, require


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('runtime', type=Path)
    parser.add_argument('shards', type=int, nargs='+')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    require(1 <= args.workers <= 8 and len(args.shards) == len(set(args.shards)) and
            all(0 <= index < 64 for index in args.shards), 'Invalid worker or shard selection')
    root = args.runtime.resolve(strict=True)
    stage = root/'staging'
    require(stage.resolve(strict=True) == stage, 'Staging root is not canonical')
    rows, digest = read_plan(root/'replay_plan.jsonl')

    def validate(row):
        episode = stage/row['id']
        require(episode.resolve(strict=True) == episode, f'{episode}: not canonical')
        for path, is_type in ((episode, stat.S_ISDIR), (episode/'arrays.npz', stat.S_ISREG),
                              (episode/'receipt.json', stat.S_ISREG)):
            mode = path.lstat().st_mode
            require(is_type(mode) and stat.S_IMODE(mode) == 0o777, f'{path}: mode or file type mismatch')
        require(completed(episode, row, digest), f'{episode}: incomplete or corrupt archive')
        original = row['original_steps']
        added = row['added_steps']
        for stride in (10, 25):
            joined = sorted(original + [step for step in added if step % stride == 0])
            require(joined == list(range(0, row['steps'], stride)), f'{episode}: invalid {stride}-step grid')
        return audit(stage, row, digest, deep=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        report = {index: dict(sum(pool.map(validate, rows[index::64]), Counter())) for index in sorted(args.shards)}
    print(json.dumps({'plan_sha256': digest, 'shards': report, 'totals': dict(sum(map(Counter, report.values()), Counter()))},
                     sort_keys=True))


if __name__ == '__main__':
    main()
