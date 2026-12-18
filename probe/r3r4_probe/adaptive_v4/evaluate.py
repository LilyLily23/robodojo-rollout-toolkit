"""Grade paired autonomous rescues and newly correct takeover requests."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

TARGETS = {'success_delta_pp': 5., 'min_clean_rescue_rate': .025, 'max_damage_rate': .02, 'new_request_recall': .20,
           'request_precision': .80, 'max_clean_false_request_delta_pp': 2.,
           'max_query_increase_over_q50': .15, 'max_query_budget_gap_vs_control': .05}


def lower_ci(groups, value, denom):
    layout = defaultdict(lambda: [0, 0])
    for group, a, b in zip(groups, value, denom, strict=True):
        layout[tuple(group)][0] += a
        layout[tuple(group)][1] += b
    x = np.asarray(list(layout.values()))
    if not len(x):
        return None
    rng = np.random.default_rng(51913)
    boot = x[rng.integers(len(x), size=(4000, len(x)))].sum(1)
    valid = boot[:, 1] > 0
    if not valid.any():
        return None
    return float(np.quantile(boot[valid, 0] / boot[valid, 1], .025))


def match(arm, events):
    alarm = arm['first_would_stop']
    if alarm is None:
        return None
    t = alarm['control_step']
    viable = [e for e in events if e['a']-50 <= t <= e['a']+10 and (e['b'] is None or t < e['b'])]
    if any(e['a'] <= t and (e['b'] is None or t < e['b']) and e not in viable for e in events):
        return None
    return min(viable, key=lambda e: abs(t-e['a']), default=None)


def experiment_controls(records, candidate, reference, labels):
    opened = {}
    for name in (candidate, reference, 'q50'):
        opened[name] = [(key, row['arms'][name]) for key,row in records if name in row['arms']]
    pairs = [(key,row) for key,row in records if reference in row['arms'] and candidate in row['arms']]
    if not pairs:
        raise ValueError('No complete reference/candidate pairs')
    counts = defaultdict(int)
    groups, diffs = [], []
    for key, pair in pairs:
        fixed, adaptive = (pair['arms'][name] for name in (reference,candidate))
        win, baseline_win = adaptive['real_verdict']=='pass', fixed['real_verdict']=='pass'
        groups.append(tuple(pair['cell'][k] for k in ('task','selector','layout')))
        diffs.append(int(win)-int(baseline_win))
        counts['baseline_success'] += baseline_win
        counts['candidate_success'] += win
        counts['rescues_total'] += win and not baseline_win
        counts['damages'] += baseline_win and not win
        manual = labels.get(key)
        if manual is None or not all(manual.get(name,{}).get('reviewed') is True for name in (reference,candidate)):
            continue
        baseline_events = manual[reference]['events']
        candidate_events = manual[candidate]['events']
        new_match = match(adaptive, candidate_events)
        first_short = adaptive['first_short_after']
        if win and not baseline_win and first_short is not None and adaptive['first_would_stop'] is None:
            if not any(e['a'] >= first_short or e['b'] is None or e['b'] > first_short for e in candidate_events):
                counts['clean_autonomous_rescues'] += 1
        counts['reviewed_pairs'] += 1
        after_short = adaptive['first_would_stop'] is not None and adaptive['first_would_stop']['after_shortening']
        if after_short:
            counts['requests_after_shortening'] += 1
            counts['matched_requests_after_shortening'] += new_match is not None
        q50 = 'q50' if 'q50' in pair['arms'] else 'branch50'
        if q50 in pair['arms'] and manual.get(q50,{}).get('reviewed') is True:
            q50_events = manual[q50]['events']
            matched = match(pair['arms'][q50], q50_events)
            missed = {e['event_id'] for e in q50_events} & {e['event_id'] for e in candidate_events}
            if matched is not None:
                missed.discard(matched['event_id'])
            counts['baseline_missed_and_persists'] += len(missed)
            counts['new_matched_requests'] += after_short and new_match is not None and new_match['event_id'] in missed
        if not baseline_events and not candidate_events:
            counts['reviewed_clean_pairs'] += 1
            counts['clean_candidate_request'] += adaptive['first_would_stop'] is not None
            counts['clean_baseline_request'] += fixed['first_would_stop'] is not None
    def ratio(num, den):
        return num/den if den else None
    matched_totals = {}
    common = set.intersection(*(set(key for key,_ in xs) for xs in opened.values()))
    for name, xs in opened.items():
        runs = [arm for key,arm in xs if key in common]
        if runs:
            matched_totals[name] = 100*sum(r['queries'] for r in runs)/sum(r['steps'] for r in runs)
    delta = 100*sum(diffs)/len(diffs)
    lcb = lower_ci(groups, diffs, np.ones(len(diffs), int))
    clean_delta = ratio(counts['clean_candidate_request']-counts['clean_baseline_request'], counts['reviewed_clean_pairs'])
    new_recall = ratio(counts['new_matched_requests'], counts['baseline_missed_and_persists'])
    precision = ratio(counts['matched_requests_after_shortening'], counts['requests_after_shortening'])
    damages = ratio(counts['damages'], counts['baseline_success'])
    clean_rescue_rate = ratio(counts['clean_autonomous_rescues'], len(pairs))
    q_increase = ratio(matched_totals.get(candidate, 0), matched_totals.get('q50', 0))
    q_gap = ratio(matched_totals.get(candidate, 0), matched_totals.get(reference, 0))
    outcomes = {'success_delta_pp':delta,'success_delta_layout_ci95_lower_pp':100*lcb if lcb is not None else None,
                'damage_rate':damages,'clean_rescue_rate':clean_rescue_rate,'new_request_recall':new_recall,'request_precision':precision,
                'clean_false_request_delta_pp':100*clean_delta if clean_delta is not None else None,
                'queries_per_100_steps':matched_totals,'query_increase_over_q50':q_increase-1 if q_increase is not None else None,
                'query_budget_gap_vs_control':abs(q_gap-1) if q_gap is not None else None}
    passed = {'success':delta >= TARGETS['success_delta_pp'] and lcb is not None and lcb > 0,
              'clean_rescues':clean_rescue_rate >= TARGETS['min_clean_rescue_rate'],
              'damage':damages is not None and damages <= TARGETS['max_damage_rate'],
              'new_requests':new_recall is not None and new_recall >= TARGETS['new_request_recall'],
              'precision':precision is not None and precision >= TARGETS['request_precision'],
              'clean_false_requests':clean_delta is not None and 100*clean_delta <= TARGETS['max_clean_false_request_delta_pp'],
              'query_budget':q_increase is not None and q_increase-1 <= TARGETS['max_query_increase_over_q50'] and
                        q_gap is not None and abs(q_gap-1) <= TARGETS['max_query_budget_gap_vs_control']}
    return {'reference':reference,'candidate':candidate,'pairs':len(pairs),'counts':dict(counts),'rates':outcomes,'targets':TARGETS,'passes':passed}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--labels', type=Path)
    p.add_argument('--split', default='full_validation')
    p.add_argument('--reference', default='clock-budget')
    p.add_argument('--candidate', default='adaptive')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    root = a.runs / 'logs' / a.split
    records = [(str(path.parent.relative_to(root)), json.loads(path.read_text())) for path in sorted(root.rglob('pair.json'))]
    labels = json.loads(a.labels.read_text()) if a.labels else {}
    report = experiment_controls(records,a.candidate,a.reference,labels)
    a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
