#!/usr/bin/env python3
"""Stage and activate the reviewed 1126 revision, retaining the first release."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

from publish_delivery import (
    BASES, BASELINE_STAGE, NEW, OLD, PARTS, REPAIRED_STAGE, check_receipt, identity,
    matches, move, occupied, read_json_file, read_plan, real_directory, receipt_summary,
    verify, write_json_atomic,
)


REVISION = '.delivery-20261126-reviewed-v2'


def reuse(previous, staged, old_rows, new_rows):
    def copy(item):
        name, row = item
        target = staged / name
        if occupied(target):
            if target.resolve(strict=True) != target or not matches(target, row):
                raise ValueError(f'Conflicting revision file {target}')
            return None
        old = old_rows.get(name)
        if old is None or (old['sha256'], old['bytes']) != (row['sha256'], row['bytes']):
            return name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.parent.resolve(strict=True) != target.parent:
            raise ValueError(f'Unexpected revision parent {target.parent}')
        with NamedTemporaryFile(dir=target.parent, prefix='.copy-', delete=False) as stream:
            temporary = Path(stream.name)
            try:
                with (previous / name).open('rb') as source:
                    shutil.copyfileobj(source, stream, length=2**21)
                stream.close()
                temporary.chmod(0o644)
                temporary.rename(target)
            finally:
                temporary.unlink(missing_ok=True)
        return None

    with ThreadPoolExecutor(max_workers=6) as workers:
        for missing in workers.map(copy, new_rows.items()):
            if missing is not None:
                print(missing)


def locate(parts, root, staged, archive, previous_ids, revision_ids):
    previous, revised = {}, {}
    for part in parts:
        paths = [candidate for candidate in (root, staged, archive) if occupied(candidate / part)]
        if len(paths) != 2 or any((path / part).resolve(strict=True) != path / part for path in paths):
            raise ValueError(f'Unexpected revision paths for {part}')
        before = [path for path in paths if identity(path / part) == previous_ids[str(part)]]
        after = [path for path in paths if identity(path / part) == revision_ids[str(part)]]
        if len(before) != 1 or len(after) != 1 or before[0] not in (root, archive) or after[0] not in (root, staged):
            raise ValueError(f'Cannot prove revision tree identities for {part}')
        previous[part], revised[part] = before[0], after[0]
    return previous, revised


def operate(base, action):
    root = base / NEW
    if not real_directory(root) or not real_directory(root / 'data') or not (base / OLD).is_symlink() or (base / OLD).readlink() != Path(NEW):
        raise ValueError('Expected the original published delivery and its relative alias')
    previous = base / REPAIRED_STAGE
    revision = base / REVISION
    for path in (previous, revision, previous / 'checks', revision / 'checks'):
        if not real_directory(path):
            raise ValueError(f'Expected a real release directory at {path}')
    staged, archive = revision / 'bundle', revision / 'previous'
    old_plan = previous / 'checks/SEALED-PLAN.jsonl'
    new_plan = revision / 'checks/SEALED-PLAN.jsonl'
    old_receipt = previous / 'bundle-verified.json'
    new_receipt = revision / 'bundle-verified.json'
    journal_path = revision / 'activation.json'
    old_digest, old_rows = read_plan(old_plan)
    new_digest, new_rows = read_plan(new_plan)
    if old_digest == new_digest or not real_directory(staged):
        raise ValueError('Expected a revision distinct from the first sealed release')

    if action in ('reuse', 'verify'):
        if occupied(journal_path):
            raise ValueError('Activation has started. Use activate or check.')
        check_receipt(old_digest, old_rows, dict.fromkeys(PARTS, root), old_receipt)
        if action == 'reuse':
            reuse(root, staged, old_rows, new_rows)
        else:
            verify(new_plan, staged, new_receipt)
        return

    if not occupied(journal_path):
        if action == 'check':
            raise ValueError('The revision has not been activated')
        check_receipt(old_digest, old_rows, dict.fromkeys(PARTS, root), old_receipt)
        check_receipt(new_digest, new_rows, dict.fromkeys(PARTS, staged), new_receipt)
        summary = read_json_file(staged / 'data/valid_takeovers/SUMMARY.json')
        qa = [json.loads(line) for line in (staged / 'data/valid_takeovers/evidence/qa.jsonl').read_bytes().splitlines()]
        counts = Counter(row['outcome'] for row in qa)
        if (len({row['id'] for row in qa}) != summary['preserved_sources'] or len(qa) != summary['preserved_sources']
                or counts != Counter(summary['by_outcome']) or not summary['independent_full_decode']
                or not all(row['verified_terminal'] and len(row['decode']) == 3 for row in qa)):
            raise ValueError('Revised release lacks complete same-run QA evidence')
        (archive / 'data').mkdir(parents=True, exist_ok=True)
        if not real_directory(archive / 'data') or any(occupied(archive / part) for part in PARTS):
            raise ValueError('Previous-release archive directory is occupied')
        journal = {
            'previous_plan_sha256': old_digest, 'revision_plan_sha256': new_digest, 'delivery': identity(root),
            'previous': {str(part): identity(root / part) for part in PARTS},
            'revised': {str(part): identity(staged / part) for part in PARTS},
        }
        write_json_atomic(journal_path, journal)
    else:
        journal = read_json_file(journal_path)
    if (journal['previous_plan_sha256'], journal['revision_plan_sha256'], journal['delivery']) != (old_digest, new_digest, identity(root)):
        raise ValueError('Activation journal refers to a different sealed revision or delivery directory')
    if not real_directory(archive / 'data') or not real_directory(staged / 'data'):
        raise ValueError('Expected real archive and staged data directories')
    before, after = locate(PARTS, root, staged, archive, journal['previous'], journal['revised'])
    check_receipt(old_digest, old_rows, before, old_receipt)
    if action == 'activate':
        check_receipt(new_digest, new_rows, after, new_receipt)
        for part in PARTS:
            if before[part] == root:
                move(root / part, archive / part, [])
            if after[part] == staged:
                try:
                    move(staged / part, root / part, [])
                except OSError:
                    if not occupied(root / part):
                        move(archive / part, root / part, [])
                    raise
        before, after = locate(PARTS, root, staged, archive, journal['previous'], journal['revised'])
    if any(after[part] != root or before[part] != archive for part in PARTS):
        raise ValueError('Activation is incomplete. Resume with the activate command.')
    result = check_receipt(new_digest, new_rows, after, new_receipt)
    print(json.dumps(receipt_summary(result), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path, choices=BASES)
    parser.add_argument('action', choices=('reuse', 'verify', 'activate', 'check'))
    args = parser.parse_args()
    base = args.base
    lock = base / BASELINE_STAGE / 'publish.lock'
    if not real_directory(lock.parent) or lock.is_symlink():
        raise ValueError(f'Unexpected publication lock at {lock}')
    with lock.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        operate(base, args.action)


if __name__ == '__main__':
    main()
