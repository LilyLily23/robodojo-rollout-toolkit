#!/usr/bin/env python3
"""Report matched WallX results against the archived pilot identities."""
import argparse
from pathlib import Path
import csv
import json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('run', type=Path)
parser.add_argument('plan', type=Path)
parser.add_argument('--wallx-audit', type=Path)
args = parser.parse_args()
run = args.run.resolve(strict=True)
with args.plan.open(newline='') as stream:
    wanted = {(g, s, l): (int(e), int(step))
              for g, s, l, e, step, _ in csv.reader(stream, delimiter='\t')}
root = run / 'production/results'
with (run / 'plan/rollouts.tsv').open(newline='') as stream:
    planned = {(row['round'], row['selector'], row['layout']): row
               for row in csv.DictReader(stream, delimiter='\t')
               if row['cohort'] == '1118-archive' and row['task'] == 'make_kong' and row['status'] == 'rerun'}
wallx_audit = {}
if args.wallx_audit:
    doc = json.loads(args.wallx_audit.read_text())
    wallx_audit = {row['output_path']: row for row in doc['rows']}
pilot_report = run / 'vpp2-e50/verify.json'
pilot = {}
if pilot_report.is_file():
    rows = json.loads(pilot_report.read_text())
    pilot = {(r['pass'], str(r['selector']), str(r['layout'])): r for r in rows}
report = []
for key, (e, step) in wanted.items():
    row = planned[key]
    if int(row['step']) != max(1, e-25):
        raise ValueError(f'WallX pair has the wrong switch: {key}')
    ledger = root / row['output_path'] / 'best_of_3.json'
    raw = json.loads(ledger.read_text()) if ledger.is_file() else {}
    checked = wallx_audit.get(row['output_path'], {})
    comparison = pilot.get(key, {})
    if comparison and comparison['switch_step'] != step:
        raise ValueError(f'VPP2 pair has the wrong switch: {key}')
    report.append(dict(round=key[0], selector=int(key[1]), layout=int(key[2]),
                       onset=e, wallx_step=int(row['step']), vpp2_step=step,
                       wallx_status=checked.get('status', 'unverified' if raw.get('complete') else 'pending'),
                       wallx_reward_pass=raw['real_success'] if raw.get('complete') else None,
                       wallx_attempts=raw.get('attempts'), wallx_ledger=str(ledger),
                       vpp2_status=comparison.get('status', 'pending'),
                       vpp2_attempts=len(comparison['attempts']) if comparison else None))
print(json.dumps(report, ensure_ascii=False, indent=2))
