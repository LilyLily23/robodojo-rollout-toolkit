"""Select an AE challenger on grouped development data and freeze paired pilot cells."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'v4'))
from onset_select import base_state, features, read, read_segment, sum_scores, with_shifts


DEFAULT = (.45, .55)
FORMS = {'max': lambda p: p.max(-1), 'short': lambda p: .60*p[..., 0]+.30*p[..., 1]+.10*p[..., 2],
         'mid': lambda p: .15*p[..., 0]+.55*p[..., 1]+.30*p[..., 2]}


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def v4(args, part, cat):
    names = {tag: next(p for p in args.scores if (p / f'{part}-{tag}.gz').is_file()) for tag, _, _ in cat['recipe']}
    rows, m, logits = read_segment(part, names)
    onset = with_shifts(m, sum_scores(features(m, logits), cat['recipe']), cat['phase_adjustment'])
    hard = ((onset > cat['threshold']) | base_state(args.interval, part, m)) & m.valid
    return rows, m, onset, hard


def ae(root, split, m):
    bank = {r['id']: r['logits'] for r in read(root / f'{split}.gz')}
    return np.stack([1. / (1. + np.exp(-m.pack([np.asarray(bank[r['id']])[:, j] for r in m.rows])))
                     for j in range(3)], axis=-1)


def fill(rows, m):
    ledgers = []
    for i, r in enumerate(rows):
        step = np.asarray(r['clocks'])
        for event in r['events']:
            obs = np.flatnonzero(step < event['a'])
            if not len(obs):
                continue
            j = obs[-1]
            lag = event['a'] - step[j]
            if not 0 < lag <= 50:
                continue
            earlier = any(v['a'] < event['a'] and v['a'] <= step[j] and
                          (v['b'] is None or step[j] < v['b']) for v in r['events'])
            if not earlier:
                ledgers.append((i, j, lag))
    return np.asarray(ledgers, dtype=int).reshape(-1, 3)


def policy(score, thresholds, mask):
    low, high = thresholds
    return np.where(mask & (score > high), 10, np.where(mask & (score > low), 25, 50))


def thresholds(candidate, onset, mask):
    values = np.sort(candidate[mask])
    source = onset[mask]
    bounds = []
    for cut in DEFAULT:
        positive = int((source > cut).sum())
        n = len(values) - positive
        bounds.append(float(values[max(n - 1, 0)]))
    return bounds


def stakes(rows, m, h, hard, ledger):
    soft = h < 50
    earlier = np.c_[np.zeros(len(rows), bool), np.maximum.accumulate((soft | hard)[:, :-1], axis=1)]
    first = soft & ~earlier
    i, j, lag = ledger.T
    possible = h[i, j] < lag
    initial = possible & first[i, j]
    clean = (m.clean & soft).any(1)
    return {'queries': int(m.valid.sum()), 'episodes': len(rows), 'q25': int((h == 25).sum()), 'q10': int((h == 10).sum()),
            'first_soft_episodes': int(first.sum()), 'events_with_prior_q50_outside_older_ab': len(ledger),
            'before_a': int(possible.sum()), 'before_a_first': int(initial.sum()),
            'known_clean_trajectories_shortened': int(clean.sum())}


def pilot(raw, rows, metric, onset, hard, onset_root, interval_root):
    import torch
    from onset_stream import Detector

    torch.set_num_threads(1)
    tasks = sorted({r['task'] for r in rows})
    answer = []
    for task in tasks:
        bins = {name: [] for name in ('risk', 'miss', 'clean', 'recovers')}
        for i, r in enumerate(rows):
            if r['task'] != task:
                continue
            for j, t in enumerate(r['clocks']):
                if t < 50 or t+50 > r['clocks'][-1] or hard[i, j]:
                    continue
                nxt = next((a for a in r['events'] if 10 < a['a'] - t <= 50), None)
                if nxt is None and not metric.clean[i, j]:
                    continue
                if any(a['a'] <= t and (a['b'] is None or t < a['b']) for a in r['events']):
                    continue
                margin = float(onset[i, j])
                if nxt is not None:
                    group = 'recovers' if r['success'] and nxt['b'] is not None else 'risk' if margin > .45 else 'miss'
                else:
                    group = 'clean'
                bins[group].append((i, j, t, margin, nxt))
        # Rotate strata to include both targeted and unaffected starting states.
        used = set()
        rejected = set()
        grid = ('risk', 'clean', 'recovers', 'miss', 'risk', 'miss', 'recovers', 'clean') * 2
        for wanted in grid:
            groups = dict.fromkeys((wanted, 'miss', 'risk', 'recovers', 'clean'))
            ordering = lambda c,g: (abs(c[3] - {'risk': .56, 'clean': .35, 'recovers': .48, 'miss': .23}[g]), c[2], rows[c[0]]['id'])
            queue = ((group, c) for group in groups for c in sorted(bins[group], key=lambda x: ordering(x, group)))
            for group, cand in queue:
                i, j, step, margin, event = cand
                r = rows[i]
                layout_key = r['selector'], r['layout']
                if layout_key in used or (i,j) in rejected:
                    continue
                folder = raw / r['id'].split('_', 1)[0] / task / f"selector{r['selector']}" / f"layout{r['layout']}"
                index = [json.loads(line) for line in (folder / 'probe' / 'alignment.jsonl').read_text().splitlines()]
                identity = index[j]
                if identity['control_step'] != step or not (folder / 'objstate.npz').is_file():
                    raise ValueError(f'Branch capture is incomplete: {folder}')
                detector = Detector(onset_root, interval_root, task)
                for item in index[:j+1]:
                    reading = detector.score(folder / 'probe' / item['probe_chunk'] / 'arrays.npz', item['control_step'])
                if reading['alarm']:
                    rejected.add((i,j))
                    continue
                with np.load(folder / 'objstate.npz', allow_pickle=False) as state:
                    if step not in state['step_idx']:
                        raise ValueError(f'State at {step} missing for {folder}')
                used.add(layout_key)
                if group in ('risk', 'miss'):
                    group = 'risk' if reading['onset_score'] > DEFAULT[0] else 'miss'
                answer.append({**{k: identity[k] for k in ('round','task','selector','layout','policy_seed')},
                               'id': r['id'], 'archive': str(folder.relative_to(raw)), 'branch_step': step,
                               'source_query': j, 'source_success': r['success'], 'stratum': group,
                               'v4_score': reading['onset_score'], 'v4_oof_score': margin, 'source_event': event,
                               'sim_version': '5.1' if task == 'fold_clothes' else '6.2'})
                break
    per = Counter(row['task'] for row in answer)
    return {'canary': [r for t in tasks for r in [x for x in answer if x['task'] == t][:2]],
            'development': answer, 'by_task': dict(per)}


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    cat = json.loads((args.v4 / 'frozen-onset.json').read_text())
    dev, mc, q, hard = v4(args, 'oof', cat)
    cal, cm, cq, ch = v4(args, 'cal', cat)
    use, cu = mc.valid & ~hard, cm.valid & ~ch
    index, ci = fill(dev, mc), fill(cal, cm)
    base = stakes(dev, mc, policy(q, DEFAULT, use), hard, index)
    base_cal = stakes(cal, cm, policy(cq, DEFAULT, cu), ch, ci)
    if args.pilot:
        plan = pilot(args.raw, dev, mc, q, hard, args.v4, args.interval)
        write(args.out / 'pilot.json', plan)
    result = {'v4_thresholds': DEFAULT, 'v4_development': base, 'v4_calibration': base_cal}
    if not args.ae:
        write(args.out / 'shadow.json', result)
        print(result, flush=True)
        return
    folds = np.asarray([r['fold'] for r in dev])
    candidates = []
    for root in args.ae:
        p = ae(root, 'oof', mc)
        for form, fn in FORMS.items():
            value = fn(p)
            for weight in (.12, .24, .36, .50, 1.):
                score = (1-weight)*q + weight*value
                lengths = np.full(mc.valid.shape, 50)
                for fold in range(3):
                    train, test = folds != fold, folds == fold
                    limits = thresholds(score[train], q[train], use[train])
                    lengths[test] = policy(score[test], limits, use[test])
                counts = stakes(dev, mc, lengths, hard, index)
                baseline_queries = base['q25'] + base['q10']
                actual_queries = counts['q25'] + counts['q10']
                if actual_queries > 1.08*baseline_queries or counts['q10'] > 1.12*base['q10']:
                    continue
                utility = counts['before_a_first'] + .20*counts['before_a'] - .015*max(0, actual_queries-baseline_queries)
                candidates.append((utility, root, form, weight, counts))
    if not candidates:
        raise ValueError('No AE candidate fit the shadow query budget')
    _, root, form, weight, counts = max(candidates, key=lambda x: x[0])
    cal_ae = ae(root, 'cal', cm)
    combined = (1-weight)*cq + weight*FORMS[form](cal_ae)
    limits = thresholds(combined, cq, cu)
    config = {'name': root.name, 'form': form, 'weight': weight, 'thresholds': limits, 'development': counts,
              'calibration': stakes(cal, cm, policy(combined, limits, cu), ch, ci),
              'weight_sha256': sha256((root / 'ae.pt').read_bytes()).hexdigest()}
    write(args.out / 'ae-frozen.json', config)
    result['ae'] = config
    result['leaderboard'] = [{'name': r.name, 'form': f, 'weight': w, 'development': c}
                             for _, r, f, w, c in sorted(candidates, key=lambda x: -x[0])[:12]]
    val, vm, vq, vh = v4(args, 'val', cat)
    vi, vu = fill(val, vm), vm.valid & ~vh
    with_score = (1-weight)*vq + weight*FORMS[form](ae(root, 'val', vm))
    result['validation'] = {'v4': stakes(val, vm, policy(vq, DEFAULT, vu), vh, vi),
                            'ae': stakes(val, vm, policy(with_score, limits, vu), vh, vi)}
    write(args.out / 'shadow.json', result)
    print(json.dumps({k:v for k,v in result.items() if k!='leaderboard'}, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('out','raw','interval','v4'):
        p.add_argument(f'--{name}', type=Path, required=True)
    p.add_argument('--scores', type=Path, nargs='+', required=True)
    p.add_argument('--ae', type=Path, nargs='+')
    p.add_argument('--pilot', action='store_true')
    main(p.parse_args())
