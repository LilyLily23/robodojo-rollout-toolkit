#!/usr/bin/env python3
"""Calibrate aligned disagreement with the plan actually issued at the last stock observation."""

import argparse
import json
from pathlib import Path

import numpy as np

from failure_baselines import PREPARED, maximal_cutoff, read_results
from fiper_functional import clocks_and_refs, evaluate
from opportunities import HERE, require, sha256_file, write_json



def ema(values, smoothing=.9, *, reset_each_stock_segment=False):
    out=[]
    last=None
    recent=None
    for row in values:
        q,value=row['q'],row['archived_issued_acc']
        chunk=row['stock_issued_q']
        if recent is None or (reset_each_stock_segment and chunk!=last):
            recent=value
        else:
            recent=smoothing*recent+(1-smoothing)*value
        last=chunk
        out.append((q,recent))
    return out


def select_fields(series, qs):
    values={int(q):v for q,v in series}
    require(all(q in values for q in qs),'All methods need truly sampled input at common q')
    return [(q,values[q]) for q in qs]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',type=Path,required=True)
    p.add_argument('--fixed-readouts',type=Path,required=True)
    p.add_argument('--active-overlap',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    require(a.output.resolve().is_relative_to(HERE),'Evidence stays in probe race-3')
    plan_path=a.phase/PREPARED
    plan=json.loads(plan_path.read_text())
    report=json.loads(a.fixed_readouts.read_text())
    overlap=json.loads(a.active_overlap.read_text())
    require(report['prepare_sha256']==overlap['sources']['prepared']==sha256_file(plan_path) and
            overlap['sources']['phase_score']==sha256_file(a.fixed_readouts), 'The evidence clocks or models changed')
    data=read_results(a.phase,plan)
    refs,wall=clocks_and_refs(data)
    sequence=overlap['raw_issued_overlap']
    cal=[k for k,row in data.items() if row[0]['role']=='calibration']
    require(len(cal)==12 and set(sequence)==set(refs)|set(cal),'Expected identical successful and held evidence')
    qs=overlap['clock']
    require(all([row['q'] for row in sequence[k]]==qs and all(0<row['aligned_slots']<50 for row in sequence[k]) for k in sequence),
            'ACC compares only generated plans with positive overlapping action slots')
    previous=report['outputs']['acc']['raw_per_episode']
    matched=sorted(set(qs).intersection(*(dict(previous[k]).keys() for k in sequence)))
    require(set(qs).difference(matched)=={575}, 'Expected one zero-overlap gap q525 to q575')
    named={
        'actual_q50_baseline_vs_fresh_raw':{k:select_fields([(r['q'],r['archived_issued_acc']) for r in v],matched) for k,v in sequence.items()},
        'actual_q50_baseline_vs_fresh_ema_09':{k:select_fields(ema(v),matched) for k,v in sequence.items()},
        'actual_q50_baseline_vs_fresh_ema_09_reset':{k:select_fields(ema(v,reset_each_stock_segment=True),matched) for k,v in sequence.items()},
        'previous_new_plan_vs_fresh_ema_09':{k:select_fields(previous[k],matched) for k in sequence},
        'llmd_on_shared_readout_clock':{k:select_fields(report['outputs']['llmd']['raw_per_episode'][k],matched) for k in sequence},
    }
    costs={}
    for key,(_,_,ledger,_) in data.items():
        if key not in refs:
            continue
        for point in ledger['replies']:
            q=point['observed_at']
            if q in qs:
                costs[key,q]=point['first_draw_ms'],point['computed_tokens_ms']
    signals={}
    outcomes={}
    for method,rollouts in named.items():
        cutoff=maximal_cutoff([rollouts[k] for k in cal],.10)
        require(cutoff['cutoff']>0,'Need a positive held successful band')
        signals[method]={k:[(q,v/cutoff['cutoff']) for q,v in rollouts[k]] for k in refs}
        source_times={(k,q):v[1] if method.startswith('llmd') else v[0] for (k,q),v in costs.items()}
        outcomes[method]={'successful_calibration':cutoff,'measured_original_rpc':evaluate(signals[method],1.,refs,wall),
            'measured_model_only_projection':evaluate(signals[method],1.,refs,source_times)['outcomes']['measured_K12_rpc_projected_25hz']}
    llmd=signals['llmd_on_shared_readout_clock']
    for name,score in signals.items():
        if name.startswith('llmd'):
            continue
        fused={k:[(q,max(a,b)) for (q,a),(step,b) in zip(score[k],llmd[k],strict=True) if step==q] for k in refs}
        require(all(len(fused[k])==len(score[k]) for k in fused),'Readout clocks differ')
        held={point:sum(pair)+80 for point,pair in costs.items()}
        outcomes[f'{name}_OR_llmd']={'empirical_union_of_individually_calibrated_components':True,
            'measured_original_rpc':evaluate(fused,1.,refs,wall),
            'sum_token_plus_first_draw_model_ms_plus_80ms':evaluate(fused,1.,refs,held)['outcomes']['measured_K12_rpc_projected_25hz']}
    for method,result in outcomes.items():
        r=result['measured_original_rpc']; m=r['outcomes']['paused']['summary']; print(method,round(r['fixed_control_prefix']['500']['auc'],3),
          *[m[key]['recall']['numerator'] for key in ('threat','loss')],m['joint_false_alarm']['numerator'],flush=True)
    write_json(a.output,{'schema':'tower-race3-actual-issued-acc-calibration/v1','observation_grid':qs,'reported_common_readout_clock':matched,
        'no_adjacent_query_overlap_at':[575],'positive_successful_layouts':cal,
        'source_sha256':{str(path):sha256_file(path) for path in (plan_path,a.fixed_readouts,a.active_overlap)},
        'comparators':'Same absolute future command slots from original issued stock plan and fresh true draw. Separate comparison uses continuously updated previous fresh plan.',
        'timing':'Readouts retain original actual K12 RPC; one-draw and token model timings are measured components projected at 25 Hz.',
        'outputs':outcomes})


if __name__=='__main__':
    main()
