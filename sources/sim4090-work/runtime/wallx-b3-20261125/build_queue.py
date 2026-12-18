#!/usr/bin/env python3
"""Freeze one WallX b3 candidate per previously handled failed rollout."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
import argparse
import csv
import hashlib
import json

import numpy as np

BUDGETS = {
    'build_tower': 1050, 'fold_clothes': 500, 'make_kong': 600,
    'pour_liquid_into_cup': 400, 'put_bottles_into_dustbin': 700, 'stack_bowls': 800,
}
CAMPAIGNS = ('1118-archive', '1118-workstation', 'r1124')


@dataclass
class Rollout:
    cohort: str
    round: str
    task: str
    selector: int
    layout: int
    t: str
    step: int
    budget: int
    traj: str
    objstate: str
    status: str
    evidence: str
    onset: int | None = None

    @property
    def key(self):
        return (self.cohort, self.round, self.task, self.selector, self.layout)

    @property
    def output_path(self):
        return (Path(self.cohort) / self.round / self.task / f'selector{self.selector}'
                / f'layout{self.layout}' / f't{float(self.t):g}')

    def launcher_row(self):
        return (self.selector, self.layout, self.t, self.traj, self.objstate,
                self.step, f'{self.cohort}/{self.round}')


def tsv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def format_layout(group, task, selector, layout):
    return group, task, int(selector.removeprefix('selector')), int(layout.removeprefix('layout'))


def write_tsv(path, rows, fields=None):
    with path.open('x', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        if fields:
            writer.writerow(fields)
        writer.writerows(rows)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def audit_archive(data):
    release = data / 'delivery_20261118'
    deliverable = release / 'data/arm4'
    picture = {r['cell']: r['gate'] for r in tsv(deliverable / 'RERENDER.tsv')}
    accepted = defaultdict(list)
    for r in tsv(deliverable / 'REAL_VERDICT.tsv'):
        if picture[r['cell']] != r['old_gate']:
            raise ValueError(f'Picture-gate mismatch: {r["cell"]}')
        if r['verdict_final'] == 'pass' and picture[r['cell']] in ('pass', 'pass_relaxed'):
            _, group, task, selector, layout, _ = r['cell'].split('/')
            accepted[format_layout(group, task, selector, layout)].append(r['cell'])
    old_runs = data / 'v2/takeover_4090/out'
    previous = defaultdict(list)
    for p in sorted(old_runs.glob('*/clean*/*/selector*/layout*/t*')):
        if p.is_dir() and any(f.name.endswith(('_episode.json', '_suffix.npz', '.mp4'))
                               and f.is_file() and f.stat().st_size for f in p.glob('attempt*')):
            _, group, task, selector, layout, _ = p.relative_to(old_runs).parts
            previous[format_layout(group, task, selector, layout)].append(str(p.relative_to(data)))
    with (release / 'takeover_cells.tsv').open(newline='') as stream:
        for task, selector, layout, t, traj, obj, budget, onset, _, group in csv.reader(stream, delimiter='\t'):
            key = format_layout(group, task, selector, layout)
            if key in accepted:
                status, evidence = 'skip_pass', accepted[key]
            elif key in previous:
                status, evidence = 'rerun', previous[key]
            else:
                status, evidence = 'no_prior_artifact', []
            prefix = '/mnt/public/hhx/Sim/'
            if not traj.startswith(prefix) or not obj.startswith(prefix):
                raise ValueError((traj, obj))
            yield Rollout('1118-archive', *key, t, max(1, int(onset) - 25), int(budget),
                          str(data / traj.removeprefix(prefix)), str(data / obj.removeprefix(prefix)),
                          status, ';'.join(evidence), int(onset))


def audit_local(data, manifest):
    for r in tsv(manifest):
        group, task, selector, layout = format_layout(r['pass'], r['task'], r['selector'], r['layout'])
        partition = {'clean1': 'farm_clean_r1', 'clean2': 'farm_clean_r2'}[group]
        path = data / 'delivery_20261118/data' / partition / task / f'selector{selector}' / f'layout{layout}'
        traj, obj = path / 'traj.npz', path / 'objstate.npz'
        archive_traj = data / 'v2' / partition / task / f'selector{selector}' / f'layout{layout}' / 'traj.npz'
        if sha256(traj) != r['traj_sha256'] or sha256(obj) != r['objstate_sha256']:
            raise ValueError(f'Mismatched workstation input under {path}')
        if archive_traj.is_file() and sha256(archive_traj) == r['traj_sha256']:
            raise ValueError(f'Workstation rollout duplicates the original shared input: {path}')
        if json.loads((path / 'episode.json').read_text()).get('success') is not False:
            raise ValueError(f'Workstation input not marked failed: {path}')
        yield Rollout('1118-workstation', group, task, selector, layout, r['t'],
                      int(r['restore_step']), int(r['budget']), str(traj), str(obj), 'rerun',
                      f"workstation:{r['historical_ledger']};legacy_takeover_pass={r['legacy_takeover_pass']}")


def audit_r1124(data, manifest):
    for r in tsv(manifest):
        group, task, selector, layout = format_layout(r['pass'], r['task'], r['selector'], r['layout'])
        path = data / 'v2/farm_r1124' / group / task / f'selector{selector}' / f'layout{layout}'
        episode = json.loads((path / 'episode.json').read_text())
        if (episode.get('real_verdict') or {}).get('verdict') != 'fail':
            raise ValueError(f'r1124 input not a confirmed failure: {path}')
        if r['status'] not in ('skip_pass', 'rerun'):
            raise ValueError(r)
        yield Rollout('r1124', group, task, selector, layout, r['t'], int(r['switch_step']),
                      int(r['L']), str(path / 'traj.npz'), str(path / 'objstate.npz'),
                      r['status'], r['evidence'])


def validate_sources(rows):
    seen = set()
    outputs = set()
    for row in rows:
        if row.key in seen or row.output_path in outputs:
            raise ValueError(f'Duplicate logical rollout or output: {row.key}')
        seen.add(row.key)
        outputs.add(row.output_path)
        if row.budget != BUDGETS[row.task]:
            raise ValueError(f'Unexpected task budget: {row}')
        if row.status != 'rerun':
            continue
        try:
            if Path(row.traj).stat().st_size == 0:
                raise OSError('empty trajectory')
            with np.load(row.objstate, allow_pickle=False) as archive:
                if row.step < 1 or row.step not in archive['step_idx']:
                    row.status = 'source_blocked'
                    row.evidence += f';missing_restore_step={row.step}'
        except (OSError, ValueError, KeyError) as exc:
            row.status = 'source_blocked'
            row.evidence += f';unreadable_input={type(exc).__name__}:{exc}'


def shard_queue(pending, dest, cells_per_shard):
    cells_root = dest / 'cells'
    cells_root.mkdir()
    by_task = defaultdict(list)
    for row in pending:
        by_task[row.task].append(row)
    strata = {}
    for task, rows in by_task.items():
        ordered = sorted(rows, key=lambda r: (r.cohort, r.round, -r.step, r.selector, r.layout))
        count = (len(ordered) + cells_per_shard - 1) // cells_per_shard
        strata[task] = [ordered[i::count] for i in range(count)]
    shards = []
    # Interleave tasks so the next allocation can run whichever task has work.
    for i in range(max(map(len, strata.values()), default=0)):
        for task in sorted(strata, key=lambda name: (name != 'make_kong', name)):
            if i >= len(strata[task]):
                continue
            rows = strata[task][i]
            path = cells_root / f'{len(shards):03d}-{task}.cells'
            write_tsv(path, (row.launcher_row() for row in rows))
            shards.append((len(shards), task, BUDGETS[task], str(path)))
    write_tsv(dest / 'index.tsv', shards)
    return len(shards)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('workstation_manifest', type=Path)
    parser.add_argument('r1124_manifest', type=Path)
    parser.add_argument('--cells-per-shard', type=int, default=8)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    data = run.parent.parent
    rows = list(audit_archive(data)) + list(audit_local(data, args.workstation_manifest))
    rows += list(audit_r1124(data, args.r1124_manifest))
    validate_sources(rows)
    result = Counter((row.cohort, row.task, row.status) for row in rows)
    dest = run / 'plan'
    dest.mkdir()
    fields = [*asdict(rows[0]), 'output_path']
    write_tsv(dest / 'rollouts.tsv', ((*asdict(row).values(), str(row.output_path)) for row in rows), fields)
    canaries = set()
    for p in (run / 'canary').glob('*.cells'):
        sel, lay, t, _, _, _, tag = p.read_text().rstrip('\n').split('\t')
        cohort, group = tag.split('/')
        canaries.add((cohort, group, p.stem, int(sel), int(lay)))
    pending = [row for row in rows if row.status == 'rerun' and row.key not in canaries]
    n_shards = shard_queue(pending, dest, args.cells_per_shard)
    counts = [dict(cohort=cohort, task=task, status=status, rollouts=count)
              for (cohort, task, status), count in sorted(result.items())]
    summary = {'counts': counts, 'shards': n_shards, 'canaries': len(canaries), 'bulk_rollouts': len(pending)}
    (dest / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
