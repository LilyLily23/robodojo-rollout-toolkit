#!/usr/bin/env python3
"""Test a one-fresh-plan entropy predictor against the currently issued q50 tail."""

import argparse
import json
from pathlib import Path

import numpy as np

from ace_reduced_calibration import model_for
from arx_kinematics import WristPositions, acc_score, entropy_profile
from failure_baselines import PREPARED, causal_sum, read_results
from fiper_functional import clocks_and_refs, evaluate, shape_groups
from opportunities import HERE, require, sha256_file, write_json


CLOCK=(475,485,490,491,495,525,575,580,590)
METHODS=('clock','one_fresh_plan','fresh_plus_active_stock_tail','two_fresh_plans')


def fresh_plan(q, pose, chunk):
    clock=np.eye(len(CLOCK))[CLOCK.index(q)]
    speed=np.linalg.norm(np.diff(pose,axis=0),axis=2)
    return np.r_[clock,(pose[-1]-pose[0]).ravel(),np.ptp(pose,axis=0).ravel(),speed.mean(axis=0),speed.max(axis=0),
                 np.abs(np.diff(chunk[:,12:],axis=0)).mean(axis=0),chunk[:,12:].mean(axis=0)]


def aligned_diff(old,new,old_jaw,new_jaw,width):
    distance=np.log1p(np.linalg.norm((new-old)/width[None],axis=2))
    jaw_delta=np.abs(new_jaw-old_jaw)
    return np.r_[distance.mean(axis=0),distance.max(axis=0),distance[:min(len(old),5)].mean(axis=0),
                 distance[-min(len(old),5):].mean(axis=0),jaw_delta.mean(axis=0),jaw_delta.max(axis=0)]


def accepted_chunks(row):
    source=Path(row['source_episode'])
    receipt=source/'acceptance.json'
    require(sha256_file(receipt)==row['acceptance_sha256'],'Approved original execution receipt changed')
    audit=json.loads(receipt.read_text())
    path=source/'record/chunks.npz'
    require(sha256_file(path)==audit['files']['record/chunks.npz']['sha256'],'Original issued plan payload changed')
    with np.load(path,allow_pickle=False) as file:
        clock=file['query_step'].astype(int).tolist()
        chunks=file['chunks']
    require(clock==row['captured_q50_queries'],'Original q50 plan clock changed')
    return dict(zip(clock,chunks,strict=True))


def extract(row,arrays,ledger,fk,cell_width):
    archive=accepted_chunks(row)
    extracted=[]
    for q in CLOCK:
        pack=arrays[f'q{q:04d}']
        require(pack.shape==(12,50,14),'Expected twelve true independent plans')
        xyz=fk(pack)
        jaw=np.clip(pack[...,12:],0,1)
        offset=q%50
        stock=archive[q-offset]
        kept=50-offset
        expected=fk(stock)
        past_grip=np.clip(stock[offset:,12:],0,1)
        clock_only=np.eye(len(CLOCK))[CLOCK.index(q)]
        base=fresh_plan(q,xyz[0],pack[0])
        old_plus=np.r_[base,aligned_diff(expected[offset:],xyz[0,:kept],past_grip,jaw[0,:kept],cell_width),acc_score(expected,xyz[0],offset)]
        relative_difference=float(np.mean(np.abs(xyz[1,:kept]-xyz[0,:kept])/np.maximum(np.ptp(xyz[0,:kept],axis=0),.001)))
        second=np.r_[base,aligned_diff(xyz[1,:kept],xyz[0,:kept],jaw[1,:kept],jaw[0,:kept],cell_width),relative_difference]
        target=float(entropy_profile(xyz[2:],cell_width).mean())
        receipt=next(x for x in ledger['replies'] if x['observed_at']==q)
        require(len(set(receipt['action_draw_noise_sha256']))==12,'Independent target sampling not verified')
        extracted.append((q,target,(clock_only,base,old_plus,second),receipt['client_wall_ms'],
                          {'q':q,'stock_issued_q':q-offset,'aligned_slots':kept,'archived_issued_acc':float(old_plus[-1])}))
    return extracted


def max_sums(series, ids):
    return {key:max(v for _,v in series[key]) for key in ids}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',required=True,type=Path)
    p.add_argument('--draw-report',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    require(a.output.resolve().is_relative_to(HERE),'Output stays in probe race-3')
    doc=a.bundle/PREPARED
    manifest=json.loads(doc.read_text())
    phase=json.loads(a.draw_report.read_text())
    require(phase['prepare_sha256']==sha256_file(doc) and manifest['suite']=='phase','Original true sampling bundle differs')
    items=read_results(a.bundle,manifest)
    refs,_=clocks_and_refs(items)
    fit_cal={key for key in items if items[key][0]['role']=='calibration'}
    keep=fit_cal | set(refs)
    widths=np.array(phase['ace_meta']['calibration_xyz_cell_width_m'])
    fk=WristPositions()
    data={key:extract(*items[key][:3],fk,widths) for key in sorted(keep)}
    observed={(key,q):lat for key in refs for q,_,__,lat,___ in data[key]}
    first=phase['rpc_latency_by_sample_count']['gpu/K=12']['latencies_ms']['first_draw_ms']['p50_p95_max']
    results={}
    for fold,training in enumerate(shape_groups(fit_cal)):
        calibration=sorted(fit_cal.difference(training))
        summary={}
        for i,method in enumerate(METHODS):
            x=np.stack([row[2][i] for key in training for row in data[key]])
            y=np.array([row[1] for key in training for row in data[key]])
            model=model_for(x,y)
            predicted={}
            target=[]
            decisions=[]
            for key in sorted(set(calibration)|set(refs)):
                rows=data[key]
                values=model.predict(np.stack([x[2][i] for x in rows])).tolist()
                predicted[key]=[(row[0],value) for row,value in zip(rows,values,strict=True)]
                if key in refs:
                    target.extend(r[1] for r in rows)
                    decisions.extend(values)
            series=causal_sum(predicted,2)
            calibrated=max_sums(series,calibration)
            cutoff=max(calibrated.values())
            output=evaluate({k:series[k] for k in refs},cutoff,refs,observed)
            from scipy.stats import spearmanr
            rank=float(spearmanr(target,decisions).statistic)
            summary[method]={'cutoff':cutoff,'calibrating_successful_trajectory_maxima':calibrated,'held_independent_K10_rank':rank,
                             'outcome':output}
            print(fold,method,'target Spearman',round(rank,3),'q500 AUC',round(output['fixed_control_prefix']['500']['auc'],3),flush=True)
        results[str(fold)]={'fit_successes':training,'calibration_successes':calibration,'methods':summary}
    write_json(a.output,{'schema':'tower-race3-one-extra-plan-ace/v1','primary':'0/fresh_plus_active_stock_tail',
        'clock':list(CLOCK),'sources':{'prepared':sha256_file(doc),'phase_score':sha256_file(a.draw_report)},
        'method':'One genuine sampled plan and the already issued archived q50 plan, keeping only shared absolute action slots. Model target is disjoint real draws 2 through 11.',
        'action_execution':False,'timing':'Original K12 RPC remains the measured request clock. The first true sequential draw time is model-only, before additional acquisition and transport.',
        'measured_first_draw_model_ms_p50_p95_max':first,'raw_issued_overlap':{k:[row[4] for row in v] for k,v in data.items()},'splits':results})


if __name__=='__main__':
    main()
