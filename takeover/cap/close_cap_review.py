"""Resolve the full CAP cohort from verified same-run evidence and recorded visual checks."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from cap_verify_receipt import digest, require


def close(root, queue, manual_path):
    manifest = json.loads((queue / 'queue.json').read_bytes())
    candidates = {name[:-5] for name in manifest['files'] if re.fullmatch(r'clean[12]_[a-z_]+_s[0-9]+_l[0-9]+\.json', name)}
    require(len(candidates) == manifest['inputs'] == 601, 'CAP terminal review needs the original 601 inputs')
    source = [json.loads(row) for row in (root / 'qa.jsonl').read_bytes().splitlines()]
    require(len(source) == len({row['case'] for row in source}) and {row['case'] for row in source} <= candidates,
            'Invalid CAP replay review identities')
    known = {row['case'] for row in source}
    hand_review = json.loads(manual_path.read_bytes()) if manual_path.is_file() else {}
    require(set(hand_review) <= candidates, 'Visual review has an unknown CAP case')
    waiting = []
    decisions = []
    for row in source:
        key = row['case']
        path = root / 'results' / key / 'receipt.json'
        receipt = json.loads(path.read_bytes())
        require(digest(path) == row['replay_receipt_sha256'] and receipt.get('driver_version') == 2
                and receipt['real_verdict'] == row['real_verdict'], f'{key}: QA is from another replay attempt')
        if row['outcome'] == 'accepted':
            require(receipt['success'] is True and not row['reasons'], f'{key}: inconsistent acceptance')
            decisions.append(row)
            continue
        require(row['outcome'] == 'review' and row['reasons'], f'{key}: invalid automatic review decision')
        if receipt['success'] is False and receipt['real_verdict']['verdict'] == 'fail':
            decisions.append(dict(row, outcome='rejected', decision_basis='complete replay with failed native reward'))
            continue
        if key in hand_review:
            reviewed = hand_review[key]
            require(reviewed['receipt_sha256'] == row['replay_receipt_sha256'] and reviewed['notes'].strip()
                    and reviewed['outcome'] in ('accepted', 'rejected'), f'{key}: stale or invalid visual adjudication')
            decisions.append(dict(row, outcome=reviewed['outcome'], decision_basis=reviewed['notes']))
            continue
        waiting.append(row)
    totals = Counter(row['outcome'] for row in decisions)
    details = {'reviewed': len(source), 'outcomes': dict(totals), 'visual_decisions_needed': waiting,
               'cases_without_replay': sorted(candidates - known)}
    report = root / 'terminal-qa-progress.json'
    report_temp = report.with_suffix('.incoming')
    report_temp.write_text(json.dumps(details, ensure_ascii=False, indent=2) + '\n')
    report_temp.replace(report)
    print(f"CAP terminal review {len(decisions)}/601, {dict(totals)}, {len(waiting)} visual checks, {601 - len(known)} awaiting replay")
    if waiting or known != candidates:
        return False
    final = root / 'qa-terminal.jsonl'
    pending = final.with_suffix('.incoming')
    pending.write_text(''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n'
                               for row in sorted(decisions, key=lambda row: row['case'])))
    pending.replace(final)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('collected', type=Path)
    parser.add_argument('queue', type=Path)
    parser.add_argument('--review', required=True, type=Path)
    args = parser.parse_args()
    if not close(args.collected.resolve(strict=True), args.queue.resolve(strict=True), args.review):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
