#!/usr/bin/env python3
"""Fit FIPER's time-varying upper conformal band on genuinely sampled tower observations."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from arx_kinematics import WristPositions, calibrated_cell_widths, entropy_profile
from failure_baselines import PREPARED, auc, case_summary, causal_sum, central_channels, maximal_cutoff, prefix_evaluate, read_results, score_case
from opportunities import HERE, REFERENCES, read_jsonl, require, sha256_file, write_json


GRID=(450,475,485,490,491,495,500,525,575,580,590)
ALPHA=.10
PAPER="https://arxiv.org/html/2510.09459v1#A1.SS3"


def shape_groups(keys):
    ids=sorted(keys,key=lambda key:sha256(f"tower-fiper-phase-shape-17003/{key}".encode()).digest())
    require(len(ids)==12,'The registered band needs twelve independent successful calibration layouts')
    return [ids[i:i+3] for i in range(0,len(ids),3)]


def fitted_band(signal, shape, calibration):
    values=np.array([[dict(signal[key])[q] for q in GRID] for key in shape])
    center=values.mean(axis=0)
    scale=np.ones_like(center)/len(GRID)
    norm={key:[(q,abs(value-center[i])/scale[i]) for i,(q,value) in enumerate(signal[key])] for key in calibration}
    cap=maximal_cutoff(norm.values(),ALPHA)
    limit=cap['cutoff']
    require(limit is not None,'Insufficient independent scores for the band')
    bands={q:(float(mean),float(mean+limit*width),float(width)) for q,mean,width in zip(GRID,center,scale,strict=True)}
    return bands,cap


def positive_anchor_entropy(items, shape, kin, k, readout):
    ranges=np.concatenate([kin(items[key][1][f'q{q:04d}'][:k]).reshape(-1,2,3) for key in shape for q in GRID])
    widths=calibrated_cell_widths(ranges)
    signals={}
    first_draws={}
    for key,(row,arrays,ledger,_) in items.items():
        if row['role']=='fit':
            continue
        series=[]
        for q in GRID:
            ys=arrays[f'q{q:04d}']
            require(ys.shape==(12,50,14),'Needs full real K12 observations to compare nested sizes')
            h=entropy_profile(kin(ys[:k]),widths)
            if readout=='all_actions_two_wrists':
                value=h.mean()
            else:
                value=h[:20].mean(axis=0).max()
            series.append((q,float(value)))
        signals[key]=series
        first_draws[key]=[v for _,v in series]
    return causal_sum(signals,2),widths,first_draws


def clocks_and_refs(items):
    refs=read_jsonl(REFERENCES)
    selected={key:refs[key] for key,x in items.items() if x[0]['role']=='test'}
    wall={(key,r['observed_at']):r['client_wall_ms'] for key,x in items.items() if key in selected for r in x[2]['replies']}
    return selected,wall


def evaluate(scores,cutoff,refs,wall):
    f={ch:{'threshold':cutoff} for ch in ('threat','loss')}
    output={}
    for name,clock in (('paused',None),('measured_K12_rpc_projected_25hz',wall)):
        predictions=central_channels(scores,refs,clock)['rows']
        cases={key:score_case(ref,predictions[key],f) for key,ref in refs.items()}
        output[name]={'summary':case_summary(refs,cases),'cases':cases}
    prefix={str(q):prefix_evaluate(scores,refs,{'cutoff':cutoff},q) for q in (500,550,600)}
    return {'fixed_control_prefix':prefix,'outcomes':output,'per_query':scores}


def summarize_bootstrap(scores, incumbent, refs, horizon):
    grouped=defaultdict(list)
    for key,result in refs.items():
        if result['steps']>=horizon:
            grouped[(result['selector'],result['layout'])].append(key)
    primary={k:max(v for q,v in scores[k] if q<=horizon) for group in grouped.values() for k in group}
    control={k:max(v for q,v in incumbent[k] if q<=horizon) for k in primary}
    groups=tuple(grouped.values())
    rng=np.random.default_rng(17003)
    delta=[]
    for draw in rng.integers(0,len(groups),(2000,len(groups))):
        keys=[key for index in draw for key in groups[index]]
        tags=[refs[key]['terminal_failure'] for key in keys]
        x=auc(tags,[primary[key] for key in keys])
        y=auc(tags,[control[key] for key in keys])
        if x is not None and y is not None:
            delta.append(x-y)
    return {'independent_layouts':len(groups),'control_horizon':horizon,'bootstrap_replicates':len(delta),
            'paired_delta_AUROC_p025_median_p975':np.percentile(delta,[2.5,50,97.5]).tolist()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--constant-report',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    require(a.output.resolve().is_relative_to(HERE),'Output stays inside the probe track')
    plan_file=a.bundle/PREPARED
    plan=json.loads(plan_file.read_text())
    published=json.loads(a.constant_report.read_text())
    require(published['prepare_sha256']==sha256_file(plan_file),'Different evidence was used for the constant bands')
    items=read_results(a.bundle,plan)
    require(plan['suite']=='phase' and len(items)==76,'Expected all 76 trajectory receipts')
    cal_set={key for key,row in items.items() if row[0]['role']=='calibration'}
    refs,clocks=clocks_and_refs(items)
    rnd_source=published['outputs']['fiper_rnd_oe_window']['raw_per_episode']
    incumbent=published['outputs']['rnd-ace-and']['raw_per_episode']
    require(all([point[0] for point in rnd_source[key]]==list(GRID) for key in cal_set | set(refs)), 'Causal score clocks must match for the band')
    kin=WristPositions()
    variants={}
    for i,shape in enumerate(shape_groups(cal_set)):
        calibrate=sorted(cal_set.difference(shape))
        obs_band,obs_cut=fitted_band(rnd_source,shape,calibrate)
        diagnostics={}
        measure={}
        for name,k in (('both_wrists',12),('both_wrists',8),('front20_higher_entropy_wrist',12)):
            tag=f'{name}/K{k}'
            entropy, width, direct=positive_anchor_entropy(items,shape,kin,k,
                    'all_actions_two_wrists' if name=='both_wrists' else 'first20_higher_entropy_wrist')
            act_band,act_cut=fitted_band(entropy,shape,calibrate)
            conditions={chan:{} for chan in ('rnd_band','ace_band','joint_band')}
            for key in refs:
                observations=[(q,(v-obs_band[q][1])/obs_band[q][2]) for q,v in rnd_source[key]]
                actions=[(q,(v-act_band[q][1])/act_band[q][2]) for q,v in entropy[key]]
                conditions['rnd_band'][key]=observations
                conditions['ace_band'][key]=actions
                conditions['joint_band'][key]=[(q,min(s,t)) for (q,s),(_,t) in zip(observations,actions,strict=True)]
            measure[tag]={k:evaluate(s,0.,refs,clocks) for k,s in conditions.items()}
            primary_scores=conditions['joint_band']
            measure[tag]['paired_q500_change_vs_K12_constant']=summarize_bootstrap(primary_scores,incumbent,refs,500)
            diagnostics[tag]={'action_band':act_band,'action_conformity':act_cut,'cartesian_cell_widths_m':width.tolist(),
                              'raw_entropy':direct}
        for key,module in measure.items():
            result=module['joint_band']
            print(i,key,'q500 AUC',result['fixed_control_prefix']['500']['auc'],'joint false alarm',result['outcomes']['paused']['summary']['joint_false_alarm'],flush=True)
        v12=diagnostics['both_wrists/K12']['raw_entropy']
        v8=diagnostics['both_wrists/K8']['raw_entropy']
        shape_corr=float(spearmanr(np.concatenate([v12[k] for k in refs]),np.concatenate([v8[k] for k in refs])).statistic)
        variants[f'split_{i}']={'shape_success_layouts':shape,'threshold_success_layouts':calibrate,'observation_band':obs_band,
            'observation_conformity':obs_cut,'method_outcomes':measure,'ace_diagnostics':diagnostics,'nested_k8_k12_entropy_ranking':shape_corr}
    write_json(a.output,{'schema':'tower-race3-fiper-time-varying-band/v1','paper':PAPER,'primary':'split_0/both_wrists/K12',
        'notes':['Calibrated on identical early phase q slots using the Appendix A.3 sample mean and absolute trajectory-wise residual maximum.',
                 'Shape and Cartesian bins fitted on three successful layouts. Nine separate successful layouts determine each simultaneous band.',
                 'K8 reuses the first eight true independent draws. All projected wall clocks use the original full K12 request; a separate native K benchmark preserves actual costs.',
                 'Results test only the eleven phase queries. The sample does not establish success-layout exchangeability across devices, control policy or interventions.'],
        'action_execution':False,'preparation_sha256':sha256_file(plan_file),'constant_report_sha256':sha256_file(a.constant_report),'variants':variants})


if __name__=='__main__':
    main()
