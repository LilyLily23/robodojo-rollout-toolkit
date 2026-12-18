"""Extend the pilot plan with layout-grouped full-rollout controls."""

import argparse
import json
from pathlib import Path


def fixed_cycle(rate, length=32):
    average = 100/rate
    if not 1 <= average <= 50:
        raise ValueError('Expected 2 to 100 queries per 100 control steps')
    positions = [round(i*average) for i in range(length+1)]
    return [b-a for a,b in zip(positions[:-1],positions[1:],strict=True)]


def freeze(args):
    plan = json.loads(args.pilot.read_text())
    assignment = json.loads(args.assignment.read_text())
    known = {tuple(layout):part for part,layouts in assignment.items() for layout in layouts}
    for part in ('full_development','full_validation'):
        plan[part] = []
    calendar = fixed_cycle(args.queries_per_100) if args.queries_per_100 is not None else None
    for round_id in ('round-03','round-04'):
        for path in sorted((args.raw / round_id).glob('*/selector*/layout*/probe/alignment.jsonl')):
            with path.open() as h:
                row = json.loads(next(h))
            task, selector, layout = (row[k] for k in ('task','selector','layout'))
            split = known[task,selector,layout]
            if split == 'fit':
                continue
            entry = {k: row[k] for k in ('round','task','selector','layout','policy_seed')}
            entry.update(sim_version='5.1' if task=='fold_clothes' else '6.2', soft_thresholds=list(args.thresholds))
            if calendar is not None:
                entry['clock_schedule'] = calendar
            plan['full_development' if split == 'calibration' else 'full_validation'].append(entry)
    if [len(plan[x]) for x in ('full_development','full_validation')] != [150,408]:
        raise ValueError('Incomplete full-rollout split')
    args.out.write_text(json.dumps(plan,indent=2)+'\n')
    print({k:len(plan[k]) for k in ('canary','development','full_development','full_validation')})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('pilot','raw','assignment','out'):
        p.add_argument(f'--{key}',type=Path,required=True)
    p.add_argument('--queries-per-100',type=float)
    p.add_argument('--thresholds',type=float,nargs=2,default=(.45,.55))
    freeze(p.parse_args())
