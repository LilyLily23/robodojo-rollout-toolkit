#!/usr/bin/env python3
"""Replay a bounded asynchronous shadow scheduler over actual measured replies."""

import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from failure_baselines import case_summary, score_case
from opportunities import HERE, REFERENCES, TRAIN, WHITE_LIST, allowlist, open_inputs, read_jsonl, registered_inputs, require, sha256_file, write_json
from readout import scorer
from score_shadow import score_order
from shadow_scheduler import ShadowScheduler


PRIMARY_ROUTES=('current-hidden__front50','hidden-peak__front50')


def guard_shadow(rows,budget,ceiling,sensor_ms,policy):
    queue=ShadowScheduler(limit_per_segment=1)
    chosen=[]
    send=0
    total_ms=0.0
    for observation in sorted(rows,key=lambda r:r['observed_at']):
        q=observation['observed_at']
        next_q=observation['next_stock_query']
        if next_q is None or send==budget:
            continue
        if policy=='latest_eligible' and next_q-q>20:
            continue
        request=queue.issue(q,next_q,'existing_frozen_gate',delay_steps=(ceiling+sensor_ms)/40.)
        if request is None:
            continue
        send+=1
        total_ms+=observation['service_ms']
        ready=q+(observation['service_ms']+sensor_ms)/40.
        allowed=queue.resolve(request,ready,observation)
        if allowed is not None:
            chosen.append(allowed | {'guard_ready':ready,'first_possible_new_E':ceil(ready)+1})
    return chosen,queue.history,{'sent':send,'returned_in_segment':len(chosen),'summed_policy_ms':total_ms}


def evaluated_shadow(base,selected,reference,thresholds):
    predictions={k:base[k].copy() for k in ('threat_points','loss_points')}
    for channel in predictions:
        score=channel.split('_')[0]+'_score'
        predictions[channel].extend([[r['observed_at'],r['guard_ready'],r[score]] for r in selected])
        predictions[channel].sort(key=lambda pt:(pt[1],pt[0]))
    return score_case(reference, {'id':reference['id']}|predictions, thresholds)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shadow-score',type=Path,required=True)
    p.add_argument('--frozen-heads',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    require(a.output.resolve().is_relative_to(HERE),'Output stays in probe race-3')
    report=json.loads(a.shadow_score.read_text())
    fits=json.loads(a.frozen_heads.read_text())
    keys=registered_inputs(TRAIN,allowlist(WHITE_LIST))
    ep={x.id:x for x in open_inputs({k:r for k,r in keys.items() if r['signals']['policy_hidden']},TRAIN.parent)}
    raw=read_jsonl(REFERENCES)
    refs={k:raw[k] for k in ep}
    result={}
    for route in PRIMARY_ROUTES:
        observed=report['routes'][route]['shadow_queries']
        rows={k:[v for v in observed if v['id']==k] for k in ep}
        baseline={}
        thresholds={}
        for fold in fits['folds']:
            item=fold['models'][route]
            path=Path(item['path'])
            require(sha256_file(path)==item['sha256'],'Frozen head changed')
            head=json.loads(path.read_text())
            detector=[scorer(head[ch]) for ch in ('threat','loss')]
            for key in fold['test_ids']:
                current=ep[key]
                pre={'threat_points':[],'loss_points':[]}
                for q,h,c in zip(current.query.tolist(),current.hidden,current.chunks,strict=True):
                    risk,loss=score_order(detector,current,h,c,q)
                    pre['threat_points'].append([q,q,risk]);pre['loss_points'].append([q,q,loss])
                baseline[key]=pre; thresholds[key]=head['calibration']
        outs={}
        for limit in (1,2,3):
            for wall in (0.,60.,80.):
                for policy in ('any_eligible','latest_eligible'):
                    tag=f'{policy}/limit-{limit}/sensor-ms-{wall:g}'
                    measurements={}
                    cases={}
                    for key in ep:
                        chosen,history,cost=guard_shadow(rows[key],limit,183.1480524,wall,policy)
                        cases[key]=evaluated_shadow(baseline[key],chosen,refs[key],thresholds[key])
                        measurements[key]={'cost':cost,'historic_timing':history,'released_queries':chosen}
                    counts=Counter()
                    for key,value in measurements.items():
                        stat=value['cost']
                        for k,v in stat.items(): counts[k]+=v
                        if refs[key]['target']=='negative': counts['negative_requests']+=stat['sent']
                    outs[tag]={'outcomes':case_summary(refs,cases),'budget_sum':dict(counts),'decisions':measurements,'scores':cases}
                    if wall==60.:
                        o=outs[tag]['outcomes']; print(route,tag,counts['sent'],o['threat']['recall']['numerator'],o['loss']['recall']['numerator'],o['joint_false_alarm']['numerator'],flush=True)
        result[route]=outs
    write_json(a.output,{'schema':'tower-race3-shadow-budget-trace-v1','guard_p95_ms_assumption':183.1480524,
        'policy':'Replay of actual measured supplemental RPCs and frozen scores. Candidate dispatch checks observed time, nominal next drive, remaining budget and a fixed p95.',
        'clock_limits':'RPC queues are replayed; telemetry delays 0, 60 and 80 ms are scenarios; no asynchronous simulator execution or changed control',
        'input_sha256':{str(p):sha256_file(p) for p in (a.shadow_score,a.frozen_heads,TRAIN,WHITE_LIST,REFERENCES)},'routes':result})


if __name__=='__main__':
    main()
