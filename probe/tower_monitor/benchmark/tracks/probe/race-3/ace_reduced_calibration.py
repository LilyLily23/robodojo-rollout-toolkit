#!/usr/bin/env python3
"""Separate ACE predictor fitting from successful-trajectory alarm calibration."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from failure_baselines import PREPARED, causal_sum, read_results
from fiper_functional import clocks_and_refs, evaluate, shape_groups, summarize_bootstrap
from opportunities import HERE, require, sha256_file, write_json


sys.path.insert(0,str(HERE.parents[2]/'race3'))
from ace_distill import FEATURES, SEED, WristPositions, measure, probe


METHODS=('clock','first-token','one-plan','two-plans','two-plans-and-token')


def model_for(x, y):
    return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(),Ridge(alpha=20.)),
                                      transformer=StandardScaler()).fit(x,y)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',required=True,type=Path)
    p.add_argument('--draw-report',required=True,type=Path)
    p.add_argument('--latency-report',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    require(a.output.resolve().is_relative_to(HERE),'Output stays in probe race-3')
    plan_path=a.bundle/PREPARED
    plan=json.loads(plan_path.read_text())
    phase=json.loads(a.draw_report.read_text())
    latency=json.loads(a.latency_report.read_text())
    require(phase['prepare_sha256']==sha256_file(plan_path) and plan['suite']=='phase','The canonical action evidence changed')
    items=read_results(a.bundle,plan)
    refs,clocks=clocks_and_refs(items)
    successful={k for k,x in items.items() if x[0]['role']=='calibration'}
    accepted_layouts={key:tuple(items[key][0][axis] for axis in ('selector','layout')) for key in items}
    require(len(successful)==len({accepted_layouts[k] for k in successful})==12 and
            not {accepted_layouts[k] for k in successful}&{accepted_layouts[k] for k in refs},'Calibration and test layouts overlap')
    rng=np.random.default_rng(SEED)
    projections=[rng.normal(0.,1/np.sqrt(d),size=(d,8)) for d in (1024,2048)]
    width=np.array(phase['ace_meta']['calibration_xyz_cell_width_m'])
    published=phase['outputs']['ace']['raw_per_episode']
    fk=WristPositions()
    require(sha256_file(fk.urdf)==phase['ace_meta']['kinematics_urdf_sha256'],'FK source changed')
    cohort={key:probe(items[key][0],width,dict(published[key]),projections,fk) for key in sorted(successful|set(refs))}
    features={key:np.array([r['features'] for r in rows],dtype=object) for key,rows in cohort.items()}
    trace_truth={key:[(r['q'],r['observed_ten_sample_entropy']) for r in rows] for key,rows in cohort.items()}
    rnd=phase['outputs']['fiper_rnd_oe_window']['raw_per_episode']
    incumbent=phase['outputs']['rnd-ace-and']['raw_per_episode']
    rnd_cut=phase['outputs']['fiper_rnd_oe_window']['calibration']['cutoff']
    require(rnd_cut>0,'Expected a positive RND cut')
    token_cost=phase['rpc_latency_by_sample_count']['gpu/K=0']['latencies_ms']['client_wall_ms']['p50_p95_max'][0]
    k12_time=phase['rpc_latency_by_sample_count']['gpu/K=12']['latencies_ms']['first_draw_ms']['p50_p95_max'][0]
    paired_speedup=latency['aggregate']['8']['speedup_median']
    minimum_scenario_ms={'clock':0,'first-token':token_cost,'one-plan':k12_time,'two-plans':2*k12_time/paired_speedup,
                         'two-plans-and-token':token_cost+2*k12_time/paired_speedup}
    order=shape_groups(successful)
    completed={}
    for number,training in enumerate(order):
        calibration=sorted(successful.difference(training))
        split={}
        for method in METHODS:
            index=FEATURES.index(method)
            x=np.concatenate([np.stack(features[k][:,index]) for k in training])
            targets=np.array([v for k in training for _,v in trace_truth[k]])
            estimator=model_for(x,targets)
            rows={}; truth=[]; predict=[]; report_rows=[]
            eval_ms=[]
            for key,status in cohort.items():
                if key in training: continue
                t0=perf_counter_ns()
                values=estimator.predict(np.stack(features[key][:,index]))
                eval_ms.append((perf_counter_ns()-t0)/1e6/len(values))
                rows[key]=[(r['q'],float(y)) for r,y in zip(status,values,strict=True)]
                if key in refs:
                    report_rows.extend(status);truth.extend([v for _,v in trace_truth[key]]);predict.extend(values)
            sums=causal_sum(rows,2)
            maxima=[max(v for _,v in sums[k]) for k in calibration]
            cutoff=float(max(maxima))
            raw_margins={key:[(q,v/cutoff) for q,v in sums[key]] for key in refs}
            fused={k:[(q,min(v,l/rnd_cut)) for (q,v),(ql,l) in zip(raw_margins[k],rnd[k],strict=True) if q==ql] for k in refs}
            require(all(len(fused[k])==len(raw_margins[k]) for k in fused),'RND and entropy need the same causal clocks')
            alone=evaluate(raw_margins,1.,refs,clocks)
            combined=evaluate(fused,1.,refs,clocks)
            print(number,method,'q500 auc',alone['fixed_control_prefix']['500']['auc'],combined['fixed_control_prefix']['500']['auc'],flush=True)
            assumed=minimum_scenario_ms[method]
            model_only={(key,q):assumed for key in refs for q,_ in fused[key]}
            lower=evaluate(fused,1.,refs,model_only)['outcomes']['measured_K12_rpc_projected_25hz']
            split[method]={'fit_rows':len(x),'threshold_positive_layouts':len(calibration),'positive_max_score':maxima,
                          'frozen_two_call_cutoff':cutoff,'held_entropy_prediction':measure(report_rows,truth,predict),
                          'actual_per_query_head_ms_p50_p95':np.percentile(eval_ms,[50,95]).tolist(),
                          'ACE_predictor_alone':alone,'RND_AND_reduced_ACE':combined,
                          'RND_AND_reduced_ACE_minimum_model_cost_scenario_ms':assumed,
                          'RND_AND_reduced_ACE_under_assumed_latency':lower,
                          'paired_q500_auc_change_vs_full_FIPER':summarize_bootstrap(fused,incumbent,refs,500)}
        completed[str(number)]={'predictor_fit_successes':training,'threshold_fit_successes':calibration,'methods':split}
    write_json(a.output,{'schema':'tower-race3-ace-reduced-independent-calibration/v1','primary':'0/two-plans',
        'conditions':['Entropy targets use independent draws 2 through 11. The two-plan head reads draws 0 and 1.',
                      'Nine disjoint successful layouts set each rollout-level cutoff after fitting a ridge head on three successful layouts.',
                      'The exact RPC clock charges the original K12 request. A faster timing scenario uses measured first-draw and batch data and is not actual K2 RPC.',
                      'RND uses the existing independent positive fitted features and original success-calibration threshold.'],
        'config_hashes':{str(path):sha256_file(path) for path in (plan_path,a.draw_report,a.latency_report)},'splits':completed})


if __name__=='__main__':
    main()
