"""Bring closed replay artefacts to the workstation and audit each result once."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

from verify_replays import QA_VERSION, digest, verify
from watch_replay import SSH

RUN = '/shared/public/hehexie/Sim/runs/repair-1126'
PRIMARY = 'dlaa_after_restore'
ALTERNATES = ('dlaa_after_restore_earlier', 'dlaa_after_restore_exact')
MOTION = 'dlaa_after_restore_motion'
MOTION_ALTERNATES = (f'{MOTION}_earlier', f'{MOTION}_exact')
KEY = re.compile(r'^[a-f0-9]{64}$')


def motion_cases(repair):
    path = repair / 'checks/vla-anchor-nonstationary.json'
    return {row['id'] for row in json.loads(path.read_bytes())} if path.is_file() else set()


def read_rows(directory):
    return {p.stem: json.loads(p.read_bytes()) for p in directory.glob('*.json') if KEY.fullmatch(p.stem)}


def complete(case):
    try:
        outer = json.loads((case/'rerender.json').read_bytes())
        inner = (case/outer['result']).resolve(strict=True)
        if not inner.is_relative_to(case) or outer['id'] != case.name:
            return False
        result = json.loads(inner.read_bytes())
        if result['id'] != case.name or result['source_traj_sha256'] != case.name or result['real_verdict']['verdict'] not in ('pass', 'fail'):
            return False
        files = [*result['videos'], result['rigid_trace'],
                 result['replayed_suffix']['path'], result['objstate_takeover']['path']]
        return len(set(files)) == len(files) == 6 and all(Path(f).name == f and (inner.parent/f).is_file()
                                                         and (inner.parent/f).stat().st_size for f in files)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return False


def download(output, keys, lanes):
    if not keys:
        return
    directory = output/'results'/PRIMARY
    incoming = output/'incoming-primary'
    directory.mkdir(parents=True, exist_ok=True)
    incoming.mkdir(exist_ok=True)
    lists = []
    for i in range(min(lanes, len(keys))):
        path = output/f'pull-results-{i}.txt'
        group = keys[i::lanes]
        path.write_text(''.join(f'{k}/\n' for k in group))
        lists.append((path, group))
    command = ['rsync', '-rt', '--recursive', '--partial-dir=.rsync-partial', '--timeout=180', '-e', shlex.join(SSH[:-1])]
    source = f'{SSH[-1]}:{RUN}/results/{PRIMARY}/'

    def transfer(batch):
        path, group = batch
        result = subprocess.run(command + [f'--files-from={path}', source, str(incoming) + '/'],
                                capture_output=True, text=True, timeout=900)
        if result.returncode:
            print(f'Replay transfer lane {path.stem} exit {result.returncode}: {result.stderr.strip()[:400]}', flush=True)
            return
        for key in group:
            case, target = incoming/key, directory/key
            if not complete(case):
                raise ValueError(f'Slurm transferred an incomplete closed replay: {key}')
            if target.exists() and not complete(target):
                backup = output/'transfer-backup'/key
                backup.parent.mkdir(exist_ok=True)
                if not backup.exists() and target.resolve() == target and backup.resolve() == backup:
                    target.rename(backup)
            if not target.exists():
                case.rename(target)

    with ThreadPoolExecutor(max_workers=len(lists)) as pool:
        list(pool.map(transfer, lists))


def read_known(output, old):
    if not old.is_file():
        return {}
    known = {}
    for row in map(json.loads, old.read_text().splitlines()):
        if row.get('qa_version') != QA_VERSION or not row.get('verified_terminal') or not row.get('rerender_json'):
            continue
        outer = output / row['rerender_json']
        if not complete(outer.parent) or digest(outer) != row['rerender_sha256']:
            continue
        inner = outer.parent / json.loads(outer.read_bytes())['result']
        if digest(inner) == row['result_sha256']:
            known[row['id']] = row
    return known


def prepare_queue(repair, output, entries):
    queue = output / 'qa-queue'
    queue.mkdir(parents=True, exist_ok=True)
    inputs = output / 'inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    baseline = repair.parent
    archives = {r['id']: baseline/'bundle'/r['source_relative_dir']/'objstate.npz'
                for r in map(json.loads,(baseline/'catalog/accepted.jsonl').read_text().splitlines())}
    for key, entry in entries.items():
        source = repair / 'queue' / 'inputs' / f'{key}.npz'
        target = inputs / source.name
        if not target.exists():
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
        archive = archives[key]
        if not archive.is_file():
            raise ValueError(f'Cannot read the sealed source state for {key}')
        row = {**entry, 'npz': str(target), 'objstate': str(archive)}
        (queue/f'{key}.json').write_text(json.dumps(row, separators=(',', ':')) + '\n')
    return queue


def import_local_receipts(repair, output):
    for profile in (PRIMARY, *ALTERNATES, MOTION, *MOTION_ALTERNATES):
        source = repair / 'local-validated' / 'results' / profile
        target = output / 'results' / profile
        for case in source.glob('*/rerender.json'):
            key = case.parent.name
            if not KEY.fullmatch(key) or (target/key).exists():
                continue
            target.mkdir(parents=True, exist_ok=True)
            shutil.copytree(case.parent, target/key, dirs_exist_ok=True)


def apply_visual_decision(answer, decision):
    if not decision or not answer.get('verified_terminal'):
        return
    reason = 'visible rail noise remains or the static background could not be scored'
    if (answer['rerender_sha256'] != decision['rerender_sha256']
            or answer['result_sha256'] != decision['result_sha256']
            or answer['decode']['head']['sha256'] != decision['head_sha256']
            or answer['reasons'] != [reason] or answer['state']['gate'] != 'pass'
            or answer['picture']['gate'] != 'review'):
        return
    answer['reasons'].clear()
    answer['outcome'] = 'accepted'
    answer['picture']['gate'] = 'pass_relaxed'
    answer['picture']['report']['visual_review'] = decision


def select(key, output, queue, threshold, risks, motion, visual_decisions):
    attempts = []
    profiles = (MOTION, *MOTION_ALTERNATES) if key in motion else (PRIMARY, *ALTERNATES, *MOTION_ALTERNATES)
    for profile in profiles:
        if not complete(output/'results'/profile/key):
            continue
        answer = verify(queue / f'{key}.json', output, profile, threshold, risks)
        apply_visual_decision(answer, visual_decisions.get(key))
        attempts.append(answer)
        if answer['outcome'] == 'accepted':
            break
    verified = [attempt for attempt in attempts if attempt.get('verified_terminal')]
    if not verified:
        if attempts:
            print(f'Missing verified VLA outcome for {key}: {attempts[-1]["reasons"]}', flush=True)
        return None
    answer = verified[-1]
    if len(attempts) > 1:
        answer['attempts'] = [{field: a.get(field) for field in ('rerender_json', 'outcome', 'reasons', 'real_verdict')}
                              for a in attempts]
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repair', type=Path)
    parser.add_argument('--final', action='store_true')
    parser.add_argument('--reanalyze', action='store_true')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--lanes', type=int, default=5)
    args = parser.parse_args()
    repair = args.repair.resolve(strict=True)
    global SSH
    SSH = [*SSH[:-1], '-o', f'ControlPath={repair}/checks/ssh/cluster', SSH[-1]]
    roots = repair / 'collected'
    roots.mkdir(exist_ok=True)
    entries = read_rows(repair / 'queue')
    if len(entries) != 720:
        raise ValueError(f'Unexpected replay queue size: {len(entries)}')
    progress = json.loads((repair / 'checks/replay-progress.json').read_bytes())
    closed = entries.keys() - set(k for keys in progress['missing_by_shard'].values() for k in keys)
    import_local_receipts(repair, roots)
    pending = sorted(k for k in closed if not complete(roots/'results'/PRIMARY/k))
    download(roots, pending, args.lanes)
    local = {p.parent.name for p in (roots/'results').glob('*/*/rerender.json') if complete(p.parent)}
    queue = prepare_queue(repair, roots, entries)
    qa = roots / 'qa.jsonl'
    risks = json.loads((repair / 'checks/risk-map.json').read_bytes())
    motion = motion_cases(repair)
    if not motion <= entries.keys():
        raise ValueError('The moving-anchor audit refers to another replay inventory')
    review_path = repair / 'checks/vla-visual-review/decisions.json'
    visual_decisions = json.loads(review_path.read_bytes()) if review_path.is_file() else {}
    if not visual_decisions.keys() <= entries.keys():
        raise ValueError('Visual review refers to another replay inventory')
    known = {} if args.reanalyze else read_known(roots, qa)
    known = {key: row for key, row in known.items()
             if key not in motion or row['rerender_json'].split('/')[1] in (MOTION, *MOTION_ALTERNATES)}
    for key, row in known.items():
        prior = row.get('picture', {}).get('report', {}).get('visual_review')
        decision = visual_decisions.get(key)
        if prior is not None and prior != decision:
            raise ValueError(f'Cached visual review differs from the receipt-bound decision for {key}')
        apply_visual_decision(row, decision)
    ready = (local - motion) | {key for key in motion
                                if any(complete(roots/'results'/p/key) for p in (MOTION, *MOTION_ALTERNATES))}
    pending = sorted(k for k in ready if k not in known or known[k]['outcome'] == 'failed'
                     and any((roots/'results'/a/k/'rerender.json').is_file() for a in (*ALTERNATES, *MOTION_ALTERNATES)))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda k: select(k, roots, queue, 3.0, risks, motion, visual_decisions), pending))
    known.update({r['id']: r for r in rows if r})
    if not set(known) <= local & entries.keys():
        raise ValueError('QA source has no complete replay in the frozen inventory')
    temporary = qa.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(known[k], ensure_ascii=False, allow_nan=False) + '\n' for k in sorted(known)))
    temporary.replace(qa)
    counts = Counter(r['outcome'] for r in known.values())
    print('Reviewed replay outputs', len(known), counts, flush=True)
    if args.final and set(known) != entries.keys():
        raise ValueError(f'{len(entries) - len(known)} exact sources do not have a verified terminal outcome yet')


if __name__ == '__main__':
    main()
