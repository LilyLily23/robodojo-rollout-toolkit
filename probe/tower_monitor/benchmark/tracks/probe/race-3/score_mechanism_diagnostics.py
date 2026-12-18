#!/usr/bin/env python3
"""Compare true policy scores on matched contact and autonomous recovery clocks."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from arx_kinematics import WristPositions, acc_score, calibrated_cell_widths, entropy_profile
from failure_baselines import PREPARED, causal_sum, llmd_full_score, maximal_cutoff, read_results, rnd_score
from opportunities import HERE, REFERENCES, read_jsonl, require, sha256_file, write_json
from score_diagnostic_raw import load_readouts


def signals(item, schedule, models, cell_widths, kin):
    _,data,ledger,_=item
    index={q:i for i,q in enumerate(data['query_step'].tolist())}
    same=[index[q] for q in schedule]
    lmd,rnd=models
    _,llmd,_=llmd_full_score(lmd,data['tokens'][same])
    novelty=rnd_score(rnd,data['observation'][same])
    scores={name:[] for name in ('llmd','rnd','ace','acc')}
    clocks={}
    previous=None
    ema=None
    for q,i,l,r in zip(schedule,same,llmd,novelty,strict=True):
        xs=data[f'q{q:04d}']
        require(xs.shape==(8,50,14),'Clock comparison needs the same eight independent samples')
        xyz=kin(xs)
        score=float(entropy_profile(xyz,cell_widths).mean())
        for name,value in (('llmd',float(l)),('rnd',float(r)),('ace',score)):
            scores[name].append((q,value))
        if previous is not None:
            distance=acc_score(previous[1],xyz[0],q-previous[0])
            if distance is not None:
                ema=distance if ema is None else .9*ema+.1*distance
                scores['acc'].append((q,ema))
        previous=q,xyz[0]
        reply=ledger['replies'][i]
        clocks[q]={field:reply[field] for field in ('client_wall_ms','computed_tokens_ms','computed_draws_ms','first_draw_ms','rpc_id')}
    for name in ('rnd','ace'):
        scores[name]=causal_sum({'case':scores[name]},2)['case']
    return scores,clocks


def evaluate(item, cal, models, reference):
    row,_,_,hashes=item
    schedule=[q['q'] for q in row['queries']]
    kin=WristPositions()
    widths=calibrated_cell_widths(np.concatenate([kin(x[1][f'q{q:04d}']).reshape(-1,2,3) for x in cal for q in schedule]))
    calibration=[signals(x,schedule,models,widths,kin)[0] for x in cal]
    case,clocks=signals(item,schedule,models,widths,kin)
    cut={name:maximal_cutoff([x[name] for x in calibration],.10)['cutoff'] for name in case}
    require(all(x is not None and x>0 for x in cut.values()),'The twelve successful calibration layouts are incomplete')
    case['fiper']=[(q,min(value/cut['rnd'],dict(case['ace'])[q]/cut['ace'])) for q,value in case['rnd']]
    acc=dict(case['acc'])
    case['vla_fail']=[(q,max(value/cut['llmd'],acc.get(q,0)/cut['acc'])) for q,value in case['llmd']]
    cut.update(fiper=1.,vla_fail=1.)
    result={}
    for method, points in case.items():
        seen=[]
        for q,value in points:
            wall=clocks[q]['client_wall_ms']
            seen.append({'q':q,'score':value,'crosses':value>cut[method],'full_k8_return_at_25hz':q+wall/40,
                         'projected_action_step_from_full_k8_rpc':math.ceil(q+wall/40)+1})
        result[method]={'constant_band':cut[method],'trace':seen,
                        'first_observed_crossing':next((v for v in seen if v['crosses']),None)}
    return {'terminal_verdict':'fail' if reference['terminal_failure'] else 'pass','reviewed_risks':reference['label_risks'],
            'visible_losing_risk_window':reference['threat_window'],'cartesian_cell_width_m':widths.tolist(),'calibration_layouts':len(cal),
            'scores':result,'clock':clocks,'measured_reply_hashes':hashes}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--fixed-readouts',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    require(a.output.resolve().is_relative_to(HERE),'Output stays within probe race-3')
    before=json.loads(a.fixed_readouts.read_text())
    models=load_readouts(before)
    refs=read_jsonl(REFERENCES)
    test_plan=json.loads((a.test/PREPARED).read_text())
    cal_plan=json.loads((a.calibration/PREPARED).read_text())
    tests=read_results(a.test,test_plan)
    cal=read_results(a.calibration,cal_plan)
    require(len(cal)==12 and len(tests)==2 and all(x[0]['role']=='calibration' for x in cal.values()),'Incomplete matched diagnostics')
    layouts=before['fit_cal_test_layouts']
    require(all([it[0]['selector'],it[0]['layout']] in layouts['test'] for it in tests.values()),'Both mechanism cases must be held out')
    result={key:evaluate(item,list(cal.values()),models,refs[key]) for key,item in tests.items()}
    for key,r in result.items():
        print(key,{m:(v['first_observed_crossing']['q'] if v['first_observed_crossing'] else None) for m,v in r['scores'].items()},flush=True)
    write_json(a.output,{'schema':'tower-race3-two-mechanism-observation-diagnostic/v1','measurements':result,
        'selection':'retrospective train-only event clock canaries with separate successful layout windows',
        'action_execution':False,'calibration_receipts':{k:v[3] for k,v in cal.items()},
        'hashes':{str(p):sha256_file(p) for p in (a.test/PREPARED,a.calibration/PREPARED,a.fixed_readouts)}})


if __name__=='__main__':
    main()
