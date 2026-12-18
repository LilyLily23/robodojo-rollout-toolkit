#!/usr/bin/env python3
"""Keep the original K2 entropy regression fixed and calibrate on independent samples."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from ace_reduced_calibration import model_for, probe, WristPositions
from ace_distill import FEATURES, SEED, TIMES
from failure_baselines import PREPARED, causal_sum, diagnostic_latency, maximal_cutoff, read_results
from fiper_functional import clocks_and_refs, evaluate
from opportunities import HERE, require, sha256_file, write_json


def feature_two_plans(q, chunks, widths, fk):
    clock = np.eye(len(TIMES))[TIMES.index(q)]
    wrists=fk(chunks)
    motion=wrists[0]
    speed=np.linalg.norm(np.diff(motion,axis=0),axis=2)
    paths=np.r_[(motion[-1]-motion[0]).ravel(), np.ptp(motion,axis=0).ravel(),speed.mean(axis=0),speed.max(axis=0),
                np.abs(np.diff(chunks[0,:,12:],axis=0)).mean(axis=0),chunks[0,:,12:].mean(axis=0)]
    spread=np.linalg.norm((wrists[1]-motion)/widths[None],axis=2)
    paired=np.r_[np.log1p(spread).mean(axis=0),np.log1p(spread).max(axis=0),np.log1p(spread[:10]).mean(axis=0),np.log1p(spread[-15:]).mean(axis=0)]
    return np.r_[clock,paths,paired]


def layout(row):
    return row['selector'],row['layout']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',type=Path,required=True)
    p.add_argument('--phase-score',type=Path,required=True)
    p.add_argument('--original-fit',type=Path,required=True)
    p.add_argument('--k2',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    require(a.output.resolve().is_relative_to(HERE),'Output stays in probe race-3')
    phase_file=a.phase/PREPARED
    phase=json.loads(phase_file.read_text())
    report=json.loads(a.phase_score.read_text())
    original=json.loads(a.original_fit.read_text())
    require(report['prepare_sha256']==sha256_file(phase_file) and original['source_sha256'][phase_file.name]==sha256_file(phase_file)
            and original['source_sha256'][a.phase_score.name]==sha256_file(a.phase_score),'Source cohort differs from the original head')
    items=read_results(a.phase,phase)
    train_rows=[row for row in phase['items'] if row['role']=='calibration']
    test_rows=[row for row in phase['items'] if row['role']=='test']
    require(len(set(map(layout,train_rows)))==12 and len(test_rows)==40 and not set(map(layout,train_rows))&set(map(layout,test_rows)),
            'Original accepted development layouts changed')
    rng=np.random.default_rng(SEED)
    projection=[rng.normal(0.,1/np.sqrt(d),size=(d,8)) for d in (1024,2048)]
    xyz=WristPositions()
    widths=np.asarray(report['ace_meta']['calibration_xyz_cell_width_m'])
    labels=report['outputs']['ace']['raw_per_episode']
    fit=[entry for row in train_rows for entry in probe(row,widths,dict(labels[row['id']]),projection,xyz)]
    assert len(fit)==132
    model=model_for(np.stack([k['features'][FEATURES.index('two-plans')] for k in fit]),np.asarray([k['observed_ten_sample_entropy'] for k in fit]))
    original_scores={(row['id'],row['q']):row['predicted_entropy'] for row in original['results']['two-plans']['predictions']}
    proposed={}; actual_ms=[]; max_error=0.
    for row in test_rows:
        key=row['id']
        arrays=items[key][1]
        z=np.stack([feature_two_plans(q,arrays[f'q{q:04d}'][:2],widths,xyz) for q in TIMES])
        predicted=model.predict(z).tolist()
        max_error=max(max_error,max(abs(value-original_scores[key,q]) for q,value in zip(TIMES,predicted,strict=True)))
        proposed[key]=list(zip(TIMES,predicted,strict=True))
    require(max_error<1e-10,'Frozen model recreation does not match original held decisions')
    regression=model.regressor_.named_steps['ridge']
    normalizer=model.regressor_.named_steps['standardscaler']
    target=model.transformer_
    coefficients=regression.coef_*target.scale_[0]/normalizer.scale_
    intercept=float(regression.intercept_*target.scale_[0]+target.mean_[0]-coefficients@normalizer.mean_)
    require(np.max(np.abs(z@coefficients+intercept-model.predict(z)))<1e-10,'Portable linear card differs from the original')
    model_card={'coefficients':coefficients.tolist(),'intercept':intercept,'cartesian_cell_width_m':widths.tolist(),
                'fit_successful_ids':[row['id'] for row in train_rows],'clock':list(TIMES),'prediction_parity_abs_max':max_error,
                'source_sha256':{str(path):sha256_file(path) for path in (phase_file,a.phase_score,a.original_fit)}}
    if a.k2 is None:
        write_json(a.output,{'schema':'tower-race3-portable-original-ace-k2-head/v1','model':model_card})
        print('Frozen original two-plan card max error',max_error,flush=True)
        return
    k2_plan=a.k2/PREPARED
    fresh=json.loads(k2_plan.read_text())
    require(fresh['suite']=='reduced-ace-calibration','Independent K2 clock is required')
    pure=read_results(a.k2,fresh)
    require(len(pure)==len({layout(x[0]) for x in pure.values()})==12 and not set(map(layout,train_rows+test_rows))&{layout(x[0]) for x in pure.values()},
            'Independent successful K2 calibration did not cover all disjoint layouts')
    scores={}; receipt={}
    for key,(row,arrays,ledger,hashes) in pure.items():
        require(ledger['policy']['stock']['backend']=='gpu' and arrays['query_step'].tolist()==list(TIMES) and all(arrays[f'q{q:04d}'].shape==(2,50,14) for q in TIMES),
                'Every true calibration reply requires two independent GPU samples on the matched eleven-query clock')
        signal=[]
        for q in TIMES:
            start=perf_counter_ns()
            features=feature_two_plans(q,arrays[f'q{q:04d}'],widths,xyz)
            signal.append((q,float(features@coefficients+intercept)))
            actual_ms.append((perf_counter_ns()-start)/1e6)
        scores[key]=signal
        receipt[key]=hashes
    summaries=causal_sum(scores,2)
    cutoff=maximal_cutoff(summaries.values(),.10)
    refs,original_clock=clocks_and_refs(items)
    actual=diagnostic_latency(pure)
    p50,p95,_=actual['gpu/K=2']['latencies_ms']['client_wall_ms']['p50_p95_max']
    candidates=causal_sum(proposed,2)
    evals={'actual_full_K12_rpc_per_observation':evaluate(candidates,cutoff['cutoff'],refs,original_clock)}
    computational=np.percentile(actual_ms,[50,95]).tolist()
    for tag,elapsed in [('warm_K2_median',p50+computational[0]),('warm_K2_tail_plus_80ms',p95+computational[1]+80.)]:
        assumptions={(key,q):elapsed for key in refs for q in TIMES}
        evals[tag]={'elapsed_ms':elapsed,'projection':evaluate(candidates,cutoff['cutoff'],refs,assumptions)['outcomes']['measured_K12_rpc_projected_25hz']}
    write_json(a.output,{'schema':'tower-race3-external-true-k2-calibration/v1','model':model_card,'cutoff':cutoff,
        'independent_success_layouts':[{'id':key,'layout':layout(row[0]),'receipt_sha256':receipt[key]} for key,row in pure.items()],
        'calibration_query_ms':actual,'head_forward_including_FK_ms_p50_p95':computational,
        'same_phase_held_K2_features_from_K12_source':evals,'calibration_source_sha256':sha256_file(k2_plan),
        'scope':'Complete active query clocks, deterministic source replay, no live dispatch. Held features use the first two genuine samples from independent K12 captures.'})
    print('Verified calibration',cutoff,'true K2 RPC p50/p95',p50,p95,flush=True)


if __name__=='__main__':
    main()
