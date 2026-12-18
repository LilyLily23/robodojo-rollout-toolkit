#!/usr/bin/env python3
"""Audit the round-03/04 dense replay, then publish with a Linux no-replace rename.

Run against a quiescent staging tree after the producer and sync have exited.
The report anchors the original inventory/checksum seals and rehashes the
original alignment logs used for the plan; it does not reread all original
payloads. Keep the emitted manifest SHA-256 independently to verify the report.
"""

import argparse
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
import ctypes
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys


SCHEMA = 'pi05-dense-replay-v1'
ROUNDS = ('round-03', 'round-04')
TASK_LAYOUTS = dict.fromkeys((
    'build_tower', 'fold_clothes', 'pour_liquid_into_cup',
    'put_bottles_into_dustbin', 'stack_bowls',
), 55) | {'make_kong': 65}
# Inventory hashes were established in input_audit.json. Each pinned inventory
# also embeds the SHA-256 of its round's original SHA256SUMS.
ORIGINAL_SEALS = {
    'round-03': (
        '386d963d0162998d8b59f2b637d7463c2fd7d2699d67fde43edb42cd4d087ee4',
        '5cde4b36417a0f77406773534836f7dfcdec49902d04bb7292d56e1cffa1a708',
    ),
    'round-04': (
        '72d79ce440be1c1cccd62534f6d5508086428f3c7fbd453d26dbfaf6384dae56',
        '92faea6627dcee2922a1d9f7f1119640f4a13063c0caa2ef840a3b4d896bd273',
    ),
}
ALIGNMENT = 'probe/alignment.jsonl'
CAMERAS = {'cam_head', 'cam_left_wrist', 'cam_right_wrist'}
OPTIONAL = {'README.md', 'canary-audit.json', 'source-audit.json'}
GENERATED = {'inventory.jsonl', 'manifest.json', 'SHA256SUMS'}
HEX = re.compile(r'[0-9a-f]{64}')
MODE = 0o777


class AuditError(Exception):
    pass


def check(ok, message):
    if not ok:
        raise AuditError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        check(key not in result, f'duplicate JSON key: {key}')
        result[key] = value
    return result


def invalid_constant(value):
    raise AuditError(f'invalid JSON constant: {value}')


def parse_json(data, label):
    try:
        return json.loads(data.decode('utf-8'), object_pairs_hook=unique_object,
                          parse_constant=invalid_constant)
    except (AuditError, ValueError) as e:
        raise AuditError(f'{label}: {e}') from e


def json_bytes(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def jsonl(data, path):
    for line_no, line in enumerate(data.splitlines(), 1):
        label = f'{path}:{line_no}'
        row = parse_json(line, label)
        check(isinstance(row, dict), f'{label}: expected a JSON object')
        yield row


def digest(data):
    return hashlib.sha256(data).hexdigest()


def signature(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def inspected_path(path, *, missing_leaf=False):
    """Check all components without following symbolic links."""
    path = Path(path).absolute()
    check('..' not in path.parts, f'parent traversal in path: {path}')
    for item in (*reversed(path.parents), path):
        try:
            st = item.lstat()
        except FileNotFoundError:
            if missing_leaf and item == path:
                return path
            raise
        check(not stat.S_ISLNK(st.st_mode), f'symlink not allowed: {item}')
        if item != path:
            check(stat.S_ISDIR(st.st_mode), f'not a directory: {item}')
    return path


def read_file(path, *, retain=False, single_link=False):
    """Read a regular file once, checking identity and metadata around the read."""
    start = path.lstat()
    check(stat.S_ISREG(start.st_mode), f'not a regular file: {path}')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as f:
        opened = os.fstat(f.fileno())
        check(stat.S_ISREG(opened.st_mode) and signature(start) == signature(opened),
              f'file changed before read: {path}')
        check(not single_link or opened.st_nlink == 1, f'hardlinked file: {path}')
        if retain:
            data = f.read()
            size = len(data)
            sha256 = digest(data)
        else:
            data = None
            h = hashlib.sha256()
            size = 0
            while chunk := f.read(1024 * 1024):
                h.update(chunk)
                size += len(chunk)
            sha256 = h.hexdigest()
        check(signature(opened) == signature(os.fstat(f.fileno())) == signature(path.lstat())
              and size == opened.st_size, f'file changed during read: {path}')
    return data, {'bytes': size, 'sha256': sha256}, signature(opened)


def int_field(obj, key, label, minimum=0):
    value = obj.get(key)
    check(type(value) is int and value >= minimum, f'{label}: invalid {key}')
    return value


def grid(round_name):
    return {f'{round_name}/{task}/selector{selector}/layout{layout}'
            for task, layouts in TASK_LAYOUTS.items()
            for selector in range(3) for layout in range(layouts)}


def check_seals(raw_root, round_name):
    base = raw_root / round_name / '_integrity'
    inv_path = inspected_path(base / 'inventory.json')
    sums_path = inspected_path(base / 'SHA256SUMS')
    inv, inv_info, _ = read_file(inv_path, retain=True)
    sums, sums_info, _ = read_file(sums_path, retain=True)
    check((inv_info['sha256'], sums_info['sha256']) == ORIGINAL_SEALS[round_name],
          f'{round_name}: sealed inventory or checksum hash mismatch')
    inventory = parse_json(inv, inv_path)
    check(isinstance(inventory, dict) and inventory.get('round') == round_name
          and inventory.get('schema') == 'pi05-probe-round-v1'
          and inventory.get('sha256_manifest') == sums_info['sha256'],
          f'{round_name}: invalid original inventory header')
    expected = grid(round_name)
    episodes = {}
    checksums = {}
    original_bytes = 0
    original_queries = 0
    check(isinstance(inventory.get('episodes'), list), f'{round_name}: invalid episode inventory')
    for episode in inventory['episodes']:
        check(isinstance(episode, dict), f'{round_name}: invalid episode')
        episode_id = episode.get('id')
        check(isinstance(episode_id, str) and episode_id in expected and episode_id not in episodes,
              f'{round_name}: invalid or repeated episode {episode_id!r}')
        episodes[episode_id] = episode
        original_queries += int_field(episode, 'queries', episode_id, 1)
        files = episode.get('files')
        check(isinstance(files, dict) and ALIGNMENT in files, f'{episode_id}: missing alignment seal')
        prefix = episode_id.split('/', 1)[1]
        for name, item in files.items():
            check(all(part not in ('', '.', '..') for part in name.split('/')) and '\n' not in name,
                  f'{episode_id}: unsafe original inventory filename {name!r}')
            path = f'{prefix}/{name}'
            check(isinstance(item, dict) and isinstance(item.get('sha256'), str)
                  and HEX.fullmatch(item['sha256']), f'{episode_id}: invalid original seal for {name}')
            checksums[path] = item['sha256']
            original_bytes += int_field(item, 'bytes', f'{episode_id}/{name}', 1)
    check(episodes.keys() == expected, f'{round_name}: incomplete original episode grid')
    for line in sums.decode('utf-8').splitlines():
        sha256, separator, path = line.partition('  ')
        check(separator and checksums.pop(path, None) == sha256,
              f'{round_name}: original checksum list disagrees at {path!r}')
    check(not checksums, f'{round_name}: original checksum list is incomplete')
    totals = inventory.get('totals')
    check(isinstance(totals, dict)
          and totals.get('episodes') == len(episodes)
          and totals.get('files') == len(sums.splitlines())
          and totals.get('bytes') == original_bytes and totals.get('queries') == original_queries,
          f'{round_name}: original inventory totals mismatch')
    seals = {
        'inventory': {'path': f'{round_name}/_integrity/inventory.json', **inv_info},
        'checksums': {'path': f'{round_name}/_integrity/SHA256SUMS', **sums_info},
        'totals': totals,
    }
    return episodes, seals


def expected_row(raw_root, episode_id, episode):
    steps = int_field(episode, 'steps', episode_id, 1)
    frames = int_field(episode, 'frames', episode_id, 1)
    queries = int_field(episode, 'queries', episode_id, 1)
    seed = int_field(episode, 'policy_seed', episode_id)
    round_name, task, selector, layout = episode_id.split('/')
    path = inspected_path(raw_root / episode_id / ALIGNMENT)
    raw, info, _ = read_file(path, retain=True)
    check(info == episode['files'][ALIGNMENT], f'{episode_id}: original alignment SHA-256/bytes mismatch')
    original = []
    for idx, row in enumerate(jsonl(raw, path)):
        step = int_field(row, 'control_step', str(path))
        check(row.get('round') == round_name and row.get('task') == task
              and int_field(row, 'selector', str(path)) == int(selector.removeprefix('selector'))
              and int_field(row, 'layout', str(path)) == int(layout.removeprefix('layout'))
              and int_field(row, 'policy_seed', str(path)) == seed
              and int_field(row, 'query_idx', str(path)) == idx and step == idx * 50,
              f'{episode_id}: invalid original query identity or grid at row {idx}')
        cameras = row.get('video_frames')
        check(isinstance(cameras, dict) and cameras.keys() == CAMERAS
              and all(isinstance(entry, dict)
                      and int_field(entry, 'frame_idx', str(path)) == step + idx
                      for entry in cameras.values()), f'{episode_id}: original video grid mismatch at {step}')
        original.append(step)
    check(original == list(range(0, steps, 50)) and queries == len(original) and frames == steps + queries,
          f'{episode_id}: original control-step, frame, or query count mismatch')
    added = [step for step in range(1, steps) if (step % 10 == 0 or step % 25 == 0) and step % 50]
    return dict(id=episode_id, steps=steps, frames=frames, policy_seed=seed, original_steps=original,
                added_steps=added, added_video_frames=[step + bisect_left(original, step) - 1 for step in added],
                added_state_rows=[step - 1 for step in added])


def audit_inputs(raw_root, plan):
    data, plan_info, _ = read_file(plan, retain=True)
    rows = {}
    for row in jsonl(data, plan):
        episode_id = row.get('id')
        check(isinstance(episode_id, str) and episode_id not in rows,
              f'{plan}: missing, invalid or duplicate plan ID {episode_id!r}')
        rows[episode_id] = row
    check(rows.keys() == set().union(*(grid(r) for r in ROUNDS)), f'{plan}: plan episode grid mismatch')
    seals = {}
    counts = {}
    for round_name in ROUNDS:
        episodes, seals[round_name] = check_seals(raw_root, round_name)
        counts[round_name] = totals = dict(episodes=0, control_steps=0, video_frames=0, original_queries=0,
                                           added_queries=0, every_10=0, every_25=0)
        for episode_id, episode in episodes.items():
            expected = expected_row(raw_root, episode_id, episode)
            row = rows[episode_id]
            # Canonical JSON equality also distinguishes booleans/floats from ints.
            for key in expected.keys() | row.keys():
                check(key in expected and key in row and json_bytes(row[key]) == json_bytes(expected[key]),
                      f'{episode_id}: replay plan mismatch in {key}')
            totals['episodes'] += 1
            totals['control_steps'] += expected['steps']
            totals['video_frames'] += expected['frames']
            totals['original_queries'] += len(expected['original_steps'])
            totals['added_queries'] += len(expected['added_steps'])
            totals['every_10'] += (expected['steps'] - 1) // 10 + 1
            totals['every_25'] += (expected['steps'] - 1) // 25 + 1
    return rows, plan_info, seals, counts


def expected_tree(rows):
    dirs = {'.'}
    files = set()
    for episode_id in rows:
        directory = Path(episode_id)
        dirs.add(episode_id)
        dirs.update(p.as_posix() for p in directory.parents)
        files.update((f'{episode_id}/arrays.npz', f'{episode_id}/receipt.json'))
    return dirs, files


def scan_tree(root, dirs, files, *, modes=False):
    """Check exact tree membership, including empty unexpected directories."""
    hits = {}
    allowed_files = files | OPTIONAL

    def visit(path, name, st):
        if name in dirs:
            check(stat.S_ISDIR(st.st_mode), f'expected directory, found different type: {path}')
        else:
            check(name in allowed_files, f'unexpected staging entry: {path}')
            check(stat.S_ISREG(st.st_mode) and st.st_nlink == 1,
                  f'expected regular file with one link: {path}')
        if modes:
            check(stat.S_IMODE(st.st_mode) == MODE, f'{path}: expected mode 0777')
        hits[name] = signature(st)
        if name in dirs:
            with os.scandir(path) as entries:
                for entry in entries:
                    child = entry.name if name == '.' else f'{name}/{entry.name}'
                    visit(Path(entry.path), child, entry.stat(follow_symlinks=False))

    visit(root, '.', root.lstat())
    missing = (dirs | files) - hits.keys()
    check(not missing, f'{root}: missing {len(missing)} required entries, e.g. {sorted(missing)[:3]}')
    return hits


def audit_episode(root, episode_id, row, plan_sha):
    receipt_name = f'{episode_id}/receipt.json'
    arrays_name = f'{episode_id}/arrays.npz'
    data, receipt_info, receipt_stat = read_file(root / receipt_name, retain=True, single_link=True)
    receipt = parse_json(data, root / receipt_name)
    expected = dict(schema=SCHEMA, id=episode_id, steps=row['added_steps'], plan_sha256=plan_sha,
                    policy_seed=row['policy_seed'], video_frames=row['added_video_frames'],
                    state_rows=row['added_state_rows'])
    check(isinstance(receipt, dict), f'{receipt_name}: expected an object')
    for key, value in expected.items():
        check(key in receipt and json_bytes(receipt[key]) == json_bytes(value),
              f'{receipt_name}: invalid {key}')
    int_field(receipt, 'bytes', receipt_name, 1)
    check(isinstance(receipt.get('sha256'), str) and HEX.fullmatch(receipt['sha256']),
          f'{receipt_name}: invalid sha256')
    _, arrays_info, arrays_stat = read_file(root / arrays_name, single_link=True)
    check(arrays_info == {key: receipt[key] for key in ('bytes', 'sha256')},
          f'{arrays_name}: receipt SHA-256/bytes mismatch')
    record = dict(row, files={'arrays.npz': arrays_info, 'receipt.json': receipt_info})
    return record, {receipt_name: receipt_stat, arrays_name: arrays_stat}


def put_generated(root, name, data):
    path = root / name
    try:
        with path.open('xb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except FileExistsError:
        # Permit an identical artifact from a prior attempt, never clobber one.
        old, _, _ = read_file(path, retain=True, single_link=True)
        check(old == data, f'{path}: stale or foreign audit artifact; remove before retrying')
    old, info, sig = read_file(path, retain=True, single_link=True)
    check(old == data, f'{path}: generated artifact changed before verification')
    return info, sig


def rename_noreplace(source, target, *, cooperative_lock=None):
    """Atomic publication on Linux; never replace even an empty target."""
    try:
        renameat2 = ctypes.CDLL(None, use_errno=True).renameat2
    except AttributeError as e:
        raise AuditError('atomic no-replace publication requires libc renameat2') from e
    renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    renameat2.restype = ctypes.c_int
    if renameat2(-100, os.fsencode(source), -100, os.fsencode(target), 1):
        err = ctypes.get_errno()
        if cooperative_lock is not None and err in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
            # CephFS does not implement RENAME_NOREPLACE. Serialize cooperating
            # publishers with a lock in the private campaign parent, then check
            # the destination under that lock and use the same-filesystem rename.
            fd = os.open(cooperative_lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, 'rb') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                check(not exists_no_follow(target), f'final path already exists: {target}')
                os.rename(source, target)
            return
        raise OSError(err, os.strerror(err), f'{source} -> {target}')


def change_mode(path, is_dir, before):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | (os.O_DIRECTORY if is_dir else 0))
    try:
        st = os.fstat(fd)
        check(signature(st) == before and (stat.S_ISDIR(st.st_mode) if is_dir else
              stat.S_ISREG(st.st_mode) and st.st_nlink == 1), f'{path}: changed before chmod')
        if stat.S_IMODE(st.st_mode) != MODE:
            os.fchmod(fd, MODE)
        st = os.fstat(fd)
        check(stat.S_IMODE(st.st_mode) == MODE and signature(st)[:-1] == before[:-1],
              f'{path}: chmod failed or data changed during chmod')
        os.fsync(fd)
        return signature(st)
    finally:
        os.close(fd)


def exists_no_follow(path):
    try:
        path.lstat()
        return True
    except FileNotFoundError:
        return False


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(raw_root, plan, root, final, workers, *, allow_cooperative_rename=False):
    check(1 <= workers <= 128, 'hash workers must be between 1 and 128')
    root = inspected_path(root)
    final = inspected_path(final, missing_leaf=True)
    check(not exists_no_follow(final), f'final path already exists: {final}')
    check(final.parent.is_dir(), f'final parent must exist: {final.parent}')
    check(stat.S_ISDIR(root.lstat().st_mode), f'staging root is not a directory: {root}')
    check(root.lstat().st_dev == final.parent.lstat().st_dev, 'staging and final must be on the same filesystem')
    fallback = None
    if allow_cooperative_rename:
        parent = root.parent.stat()
        check(parent.st_uid == os.getuid() and stat.S_IMODE(parent.st_mode) == 0o700,
              'cooperative rename requires a private campaign parent')
        fallback = root.parent / '.publish.lock'
    for dest, source in ((root, final), (root, raw_root), (final, raw_root)):
        check(not (dest.is_relative_to(source) or source.is_relative_to(dest)),
              f'paths overlap: {dest} and {source}')
    check(not plan.is_relative_to(root), 'keep the replay plan outside the staging payload')
    rows, plan_info, seals, counts = audit_inputs(raw_root, plan)
    dirs, files = expected_tree(rows)
    generated = {name for name in GENERATED if exists_no_follow(root / name)}
    before = scan_tree(root, dirs, files | generated)
    optional = {name: read_file(root / name, single_link=True)[1:]
                for name in sorted(OPTIONAL & before.keys())}
    if 'source-audit.json' in optional:
        source_bytes, source_info, source_sig = read_file(root / 'source-audit.json', retain=True, single_link=True)
        source_report = parse_json(source_bytes, root / 'source-audit.json')
        check(isinstance(source_report, dict) and (source_info, source_sig) == optional['source-audit.json']
              and source_report.get('complete_coverage') is True
              and source_report.get('original_round_seals') == seals,
              'source-audit.json: original input seal or coverage mismatch')
        source_rounds = source_report.get('rounds', {})
        check(isinstance(source_rounds, dict) and source_rounds.keys() == seals.keys(),
              'source-audit.json: unexpected round grid')
        for name, seal in seals.items():
            counts_expected = seal['totals']
            source_round = source_rounds[name]
            check(isinstance(source_round, dict) and source_round.get('episodes') == counts_expected['episodes']
                  and source_round.get('files') == 6 * counts_expected['episodes'] + counts_expected['queries']
                  and type(source_round.get('bytes')) is int and 0 < source_round['bytes'] <= counts_expected['bytes'],
                  f'source-audit.json: {name} does not cover all consumed files')

    def worker(episode_id):
        return audit_episode(root, episode_id, rows[episode_id], plan_info['sha256'])

    records = []
    all_checksums = {}
    for round_counts in counts.values():
        round_counts['arrays_bytes'] = 0
        round_counts['receipt_bytes'] = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for record, signatures in pool.map(worker, sorted(rows)):
            check(all(before[name] == sig for name, sig in signatures.items()),
                  f"{record['id']}: episode changed after initial tree scan")
            records.append(record)
            for name, info in record['files'].items():
                all_checksums[f"{record['id']}/{name}"] = info['sha256']
            round_counts = counts[record['id'].split('/', 1)[0]]
            round_counts['arrays_bytes'] += record['files']['arrays.npz']['bytes']
            round_counts['receipt_bytes'] += record['files']['receipt.json']['bytes']
    for name, (info, sig) in optional.items():
        check(before[name] == sig, f'{name}: changed after initial tree scan')
        all_checksums[name] = info['sha256']

    check(scan_tree(root, dirs, files | generated) == before, 'staging tree changed during audit')
    inventory, before['inventory.jsonl'] = put_generated(
        root, 'inventory.jsonl', b''.join(json_bytes(record) for record in records))
    totals = {key: sum(round_counts[key] for round_counts in counts.values())
              for key in next(iter(counts.values()))}
    metadata = dict(schema=SCHEMA, mode='0777', plan=plan_info, original_round_seals=seals,
                    rounds=counts, totals=totals, array_files=len(records), receipt_files=len(records),
                    inventory={'path': 'inventory.jsonl', **inventory},
                    optional_files={name: info for name, (info, _) in optional.items()},
                    checksum_file='SHA256SUMS')
    manifest, before['manifest.json'] = put_generated(root, 'manifest.json', json_bytes(metadata))
    all_checksums.update({'inventory.jsonl': inventory['sha256'], 'manifest.json': manifest['sha256']})
    sum_data = ''.join(f'{sha256}  {name}\n' for name, sha256 in sorted(all_checksums.items())).encode()
    sums, before['SHA256SUMS'] = put_generated(root, 'SHA256SUMS', sum_data)
    # Creating audit files modifies the staging root's directory size/timestamps.
    now = scan_tree(root, dirs, files | GENERATED)
    check(now['.'][:2] == before['.'][:2], 'staging root was replaced')
    before['.'] = now['.']
    check(now == before, 'staging entries changed after audit artifact generation')
    after = {}
    # Keep the root private until all contained permissions and hashes are settled.
    for name in sorted(now, key=lambda p: (p != '.', p.count('/'), p), reverse=True):
        after[name] = change_mode(root / name, name in dirs, now[name])
    check(scan_tree(root, dirs, files | GENERATED, modes=True) == after,
          'staging tree changed before rename')
    rename_noreplace(root, final, cooperative_lock=fallback)
    check(not exists_no_follow(root), 'rename did not remove staging path')
    fsync_dir(final.parent)
    if root.parent != final.parent:
        fsync_dir(root.parent)
    published = scan_tree(final, dirs, files | GENERATED, modes=True)
    check(published.pop('.')[:-1] == after.pop('.')[:-1] and published == after,
          'published tree differs from the audited tree')
    return dict(path=str(final), manifest_sha256=manifest['sha256'], sha256sums_sha256=sums['sha256'],
                totals=totals, rounds=counts, published_files=len(files) + len(optional) + len(GENERATED),
                published_directories=len(dirs), mode='0777')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', required=True, type=Path)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--staging-root', type=Path)
    parser.add_argument('--final', type=Path)
    parser.add_argument('--hash-workers', type=int, default=4)
    parser.add_argument('--audit-inputs-only', action='store_true')
    parser.add_argument('--allow-cooperative-rename', action='store_true',
                        help='allow lock + checked atomic rename on CephFS')
    args = parser.parse_args(argv)
    if not args.audit_inputs_only and (args.staging_root is None or args.final is None):
        parser.error('--staging-root and --final are required when publishing')
    try:
        raw = inspected_path(args.raw_root)
        plan = inspected_path(args.plan)
        if args.audit_inputs_only:
            _, info, seals, counts = audit_inputs(raw, plan)
            report = dict(plan=info, original_round_seals=seals, rounds=counts)
        else:
            report = publish(raw, plan, args.staging_root, args.final, args.hash_workers,
                             allow_cooperative_rename=args.allow_cooperative_rename)
    except (AuditError, OSError, UnicodeError) as e:
        print(f'audit/publication failed: {e}', file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
