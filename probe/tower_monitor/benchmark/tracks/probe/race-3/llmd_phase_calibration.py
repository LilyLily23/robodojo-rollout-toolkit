#!/usr/bin/env python3
"""Audit phase-dependent calibration on exact fixed-prior q50 detector traces."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from failure_baselines import auc, case_summary, central_channels, maximal_cutoff, prefix_evaluate, score_case
from fiper_functional import shape_groups
from opportunities import HERE, REFERENCES, read_jsonl, require, sha256_file, write_json


TIMES=tuple(range(50,651,50))
METHODS=("llmd","llmd_projected","fixed_prior_pooled","rnd_oe")


def schedule(points):
    values=dict(points)
    require(all(q in values for q in TIMES),"Every analysis trajectory needs an actual q50 point through q650")
    return np.asarray([values[q] for q in TIMES])


def calibrate(values, reference, held):
    shape=np.array([values[key] for key in reference])
    mean=np.mean(shape,axis=0)
    deviation=np.sqrt(np.mean((shape-mean)**2,axis=0))
    scaled=np.maximum(deviation,float(np.median(deviation))*.5+1e-6)
    original=maximal_cutoff([list(zip(TIMES,values[k],strict=True)) for k in held],.10)
    adapted=maximal_cutoff([list(zip(TIMES,np.abs(values[k]-mean)/scaled,strict=True)) for k in held],.10)
    cutoff=original['cutoff']
    size=adapted['cutoff']
    require(size is not None and cutoff is not None,"Expected nine successful, disjoint q50 calibration rollouts")
    return {'constant':(np.repeat(cutoff,len(TIMES)),np.repeat(max(1e-6,cutoff),len(TIMES))),
            'time_varying':(mean+size*scaled,scaled),
            'mean':mean.tolist(),'phase_scale':scaled.tolist(), 'max_positive_residual':size}


def evaluate(scores,refs):
    s=central_channels(scores,refs)['rows']
    f={ch:{'threshold':0.} for ch in ('threat','loss')}
    cases={k:score_case(r,s[k],f) for k,r in refs.items()}
    return {'timestamp_bounded_first_alarm':case_summary(refs,cases),'cases':cases,
            'fixed_prefixes':{str(q):prefix_evaluate(scores,refs,{'cutoff':0.},q) for q in (250,450,500,550,600,650)}}


def bootstrap(incumbent, competing, refs, horizon):
    groups=defaultdict(list)
    for key,ref in refs.items():
        if ref['steps']>=horizon:
            groups[(ref['selector'],ref['layout'])].append(key)
    group=tuple(groups.values())
    base={k:max(v for q,v in incumbent[k] if q<=horizon) for keys in group for k in keys}
    shape={k:max(v for q,v in competing[k] if q<=horizon) for k in base}
    rng=np.random.default_rng(17003)
    changes=[]
    for draw in rng.integers(0,len(group),(1600,len(group))):
        identifiers=[k for i in draw for k in group[i]]
        labels=[refs[k]['terminal_failure'] for k in identifiers]
        before=auc(labels,[base[k] for k in identifiers])
        after=auc(labels,[shape[k] for k in identifiers])
        if before is not None and after is not None:
            changes.append(after-before)
    return {'held_layouts':len(group),'p025_p50_p975_auc_change':np.percentile(changes,[2.5,50,97.5]).tolist()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full-q50-score',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    require(a.output.resolve().is_relative_to(HERE),'Output stays within probe race-3')
    report=json.loads(a.full_q50_score.read_text())
    require(report['suite']=='full-q50-calibration' and report['completed']==76,'Expected the matched full-q50 train-only diagnostic')
    reference_map=read_jsonl(REFERENCES)
    head=report['outputs']['llmd']['raw_per_episode']
    identifiers=[key for key in head if key in reference_map]
    refs={key:reference_map[key] for key in identifiers}
    positive=sorted(set(head).difference(refs))
    require(len(positive)==12 and len(refs)==40,'Source cohorts were altered')
    results={}
    for index,shape_ids in enumerate(shape_groups(positive)):
        cases={}
        cal=sorted(set(positive).difference(shape_ids))
        for method in METHODS:
            values={key:schedule(seq) for key,seq in report['outputs'][method]['raw_per_episode'].items()}
            bands=calibrate(values,shape_ids,cal)
            output={}
            for form in ('constant','time_varying'):
                band,width=bands[form]
                margins={key:list(zip(TIMES,((values[key]-band)/width).tolist(),strict=True)) for key in refs}
                output[form]={'cutoffs':band.tolist(),'modulation':width.tolist(),'scores':margins,'metrics':evaluate(margins,refs)}
            drift={str(q):bootstrap(output['constant']['scores'],output['time_varying']['scores'],refs,q) for q in (500,650)}
            cases[method]=output | {'independent_shape_mean':bands['mean'],'band_bootstrap':drift}
        output=cases['llmd']
        print(index,{form:(row['metrics']['fixed_prefixes']['500']['auc'],row['metrics']['timestamp_bounded_first_alarm']['joint_false_alarm'])
                for form,row in output.items() if form in ('constant','time_varying')},flush=True)
        results[f'split_{index}']={'shape_successes':shape_ids,'calibrating_successes':cal,'methods':cases}
    write_json(a.output,{'schema':'tower-race3-llmd-phase-clock-bands/v1','primary':'llmd/split_0','observed_queries':list(TIMES),
        'alpha':.1,'source_hashes':{'full_q50_score':sha256_file(a.full_q50_score),'reviewed_references':sha256_file(REFERENCES)},
        'bounds':'Initial denoise token metric remains fixed. A rank-9 maximum over successful residual traces sets a time-varying cutoff.',
        'coverage':'All tested trajectories contribute identical q50 slots through 650; the report includes all human denominators and is not a full-horizon replay.',
        'splits':results})


if __name__=='__main__':
    main()
