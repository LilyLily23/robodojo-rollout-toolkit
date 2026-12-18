#!/usr/bin/env python3
"""Score causal changes from the last stock observation and audit actual shadow opportunities."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from arx_kinematics import WristPositions, acc_score
from failure_baselines import maximal_cutoff, llmd_score, rnd_score, rnd_networks
from fiper_functional import evaluate
from opportunities import HERE, REFERENCES, TRAIN, WHITE_LIST, allowlist, open_inputs, read_jsonl, registered_inputs, require, sha256_file, write_json
from score_shadow import load_batch


@dataclass(frozen=True)
class PhasePacket:
    observed_at: int
    available_at: float
    llmd: float
    rnd: float


def query_rise(anchor, current):
    q=current.observed_at
    if q%50==0 or anchor.observed_at!=q//50*50:
        raise ValueError('A matched active stock anchor and a positive offset are required')
    if current.available_at<q or anchor.available_at<anchor.observed_at:
        raise ValueError('A causal packet can only be ready after observation')
    lmd=math.log((current.llmd+1e-12)/(anchor.llmd+1e-12))
    rnd=math.log((current.rnd+1e-12)/(anchor.rnd+1e-12))
    ready=max(anchor.available_at,current.available_at)
    return {'observed_at':q,'anchor_q':anchor.observed_at,'available_at':ready,'earliest_E':math.ceil(ready)+1,
            'age':q-anchor.observed_at,'expired':ready>=anchor.observed_at+50,'llmd_rise':lmd,'rnd_rise':rnd,'score':max(lmd,rnd)}


def inspect_source(bundle, refs, episodes, assumptions):
    plan,data,_=load_batch(bundle)
    source=json.loads((bundle/'score.json').read_text())
    readouts=source['routes']['hidden-peak__front50']['shadow_queries']
    frozen={(r['id'],r['observed_at']):r for r in readouts}
    events=[]
    fk=WristPositions()
    positive=[k for k,row in refs.items() if row.get('threat_window')]
    for key,queries in data.items():
        ep=episodes[key]
        for receipt,_,chunk in queries:
            q=receipt['observed_at']
            row=frozen[key,q]
            require(row['rpc_id']==receipt['rpc_id'] and row['fold'] is not None,'Shadow score has no matching actual reply')
            q0=max(int(x) for x in ep.query if x<q)
            old=ep.chunks[np.flatnonzero(ep.query==q0)[0]]
            delta=q-q0
            require(0<delta<50,'Actual proposal does not overlap the active plan')
            current_xyz=fk(chunk)
            prior_xyz=fk(old)
            available=delta+row['service_ms']/40.
            e=math.ceil(q0+available)+1
            cases={}
            for scenario,ms in assumptions.items():
                elapsed=row['service_ms']+ms if scenario.startswith('actual') else ms
                ready=q+elapsed/40.
                cases[scenario]={'ready':ready,'E':math.ceil(ready)+1}
            events.append({'id':key,'q':q,'archived_q':q0,'absolute_overlap_slots':50-delta,'aligned_ACC':acc_score(prior_xyz,current_xyz,delta),
                'extra_rpc_id':row['rpc_id'],'server_model_ms':receipt['server_model_ms'],'measured_ms':row['service_ms'],
                'shadow_threat_margin':row['threat_score']-row['threat_calibration_threshold'],
                'shadow_loss_margin':row['loss_score']-row['loss_calibration_threshold'],'measured_earliest_E':e,'scenarios':cases})
    require(len(events)==len(frozen)==plan['planned_shadow_calls'],'Incomplete true shadow cohort')
    coverage={}
    for scenario in assumptions:
        counts=Counter(); cases={}
        for key in positive:
            left,right=refs[key]['threat_window']
            all_events=[r for r in events if r['id']==key]
            relevant=[r for r in all_events if left<=r['q']<right]
            crossing=[r for r in relevant if r['shadow_threat_margin']>0]
            available=[r for r in crossing if r['scenarios'][scenario]['ready']<right]
            executable=[r for r in available if r['scenarios'][scenario]['E']<right]
            if not relevant:
                status='no_observation_in_visible_window'
            elif not crossing:
                status='frozen_score_below_band'
            elif not available:
                status='scored_reply_after_window'
            elif not executable:
                status='scored_reply_cannot_issue_before_window_end'
            else:
                status='scored_reply_can_issue_before_window_end'
            counts[status]+=1
            cases[key]={'window':[left,right],'q_observed':[r['q'] for r in relevant],
                'q_crossed':[r['q'] for r in crossing],'q_available':[r['q'] for r in available],
                'projected_E':[r['scenarios'][scenario]['E'] for r in executable],
                'observed_earlier_that_arrive_inside_window':[r['q'] for r in all_events if r['q']<left and left<=r['scenarios'][scenario]['ready']<right],
                'status':status}
        coverage[scenario]={'human_window_count':len(positive),'causal_attribution':dict(counts),'cases':cases}
    return {'events':events,'coverage':coverage,'planned_extra_queries':len(events),
            'latency_ms_p50_p95':np.percentile([x['measured_ms'] for x in events],[50,95]).tolist(),
            'aligned_ACC_p50_p95':np.percentile([x['aligned_ACC'] for x in events],[50,95]).tolist()}


def sweep_readout(phase, plan, refs, overlap, grid, phase_dir, runtime):
    method=('llmd_projected','llmd','rnd_oe','llmd-acc-or','rnd-ace-and')
    raw={name:phase['outputs'][name]['raw_per_episode'] for name in method}
    cheap=phase['rpc_latency_by_sample_count']['gpu/K=0']['latencies_ms']['client_wall_ms']['p50_p95_max']
    positive={x['id'] for x in plan['items'] if x['role']=='calibration'}
    check={role:{(x['selector'],x['layout']) for x in plan['items'] if x['role']==role} for role in ('fit','calibration','test')}
    require(tuple(len(check[x]) for x in check)==(24,12,37) and all(not v&w for k,v in check.items() for j,w in check.items() if k!=j),
            'Positive fit, positive calibration and held layouts must be disjoint')
    ids=set(refs)|positive
    ledger={}
    latency_by_mode={}
    k0_measure={}
    for key in ids:
        receipt=json.loads((phase_dir/key/'diagnostic-rpc.json').read_text())
        require(receipt['policy']['stock']['backend']=='gpu','Score calibration requires a matched feature device')
        ledger[key]={r['observed_at']:r for r in receipt['replies']}
        if key in refs:
            for r in receipt['replies']:
                q=r['observed_at']
                if not r['action_draw_noise_sha256']:
                    k0_measure[key,q]=r['client_wall_ms']
    host_p50,host_p95,_=runtime['measured_cpu_readout_ms_p50_p95_max']
    modes=('measured_original_rpc','token_only_p50_counterfactual','token_only_p95_plus_80ms')
    for mode in modes:
        latency_by_mode[mode]={}
        for key in refs:
            for q in set(grid)|{x//50*50 for x in grid}:
                actual=ledger[key][q]
                if mode==modes[0]:
                    time=actual['client_wall_ms']
                elif mode==modes[1]:
                    time=k0_measure.get((key,q),cheap[0])+host_p50
                else:
                    time=k0_measure.get((key,q),cheap[1])+host_p95+80.
                latency_by_mode[mode][key,q]=time
    variants={}
    absolute={
        'absolute_exact_llmd':'llmd', 'absolute_projected_llmd':'llmd_projected','absolute_rnd':'rnd_oe',
        'original_vla_or':'llmd-acc-or','original_fiper_and':'rnd-ace-and',
    }
    for label,name in absolute.items():
        if not all(set(grid)<=dict(raw[name][key]).keys() for key in ids):
            continue
        variants[label]={key:[(q,dict(raw[name][key])[q]) for q in grid] for key in ids}
    if overlap is not None:
        candidates=overlap['raw_issued_overlap']
        variants['issued_tail_ACC']={key:[(r['q'],r['archived_issued_acc']) for r in candidates[key]] for key in ids}
    for name in ('projected','exact'):
        lmd_source=raw['llmd_projected' if name=='projected' else 'llmd']
        fused={}; solo={}; visual={}
        for key in ids:
            lmd=dict(lmd_source[key]); rnd=dict(raw['rnd_oe'][key]); seq=[]
            for q in grid:
                qa=q//50*50
                seq.append(query_rise(PhasePacket(qa,qa,lmd[qa],rnd[qa]),PhasePacket(q,q,lmd[q],rnd[q])))
            fused[key]=[(r['observed_at'],r['score']) for r in seq]
            solo[key]=[(r['observed_at'],r['llmd_rise']) for r in seq]
            visual[key]=[(r['observed_at'],r['rnd_rise']) for r in seq]
        variants[f'anchor_relative_{name}_llmd_or_rnd']=fused
        variants[f'anchor_relative_{name}_llmd']=solo
    variants['anchor_relative_rnd']=visual
    results={}
    for name,series in variants.items():
        cut=maximal_cutoff([series[key] for key in positive],.10)
        frozen=phase['outputs'][absolute[name]]['calibration']['cutoff'] if name in absolute else None
        modes_out={}
        for mode,timing in latency_by_mode.items():
            if mode!=modes[0] and (name in ('original_vla_or','original_fiper_and','issued_tail_ACC')):
                continue
            measured={k:values for k,values in series.items() if k in refs}
            joint={}
            for key,seq in measured.items():
                for q,_ in seq:
                    qa=q//50*50
                    latency=timing[key,q]
                    if name.startswith('anchor_relative'):
                        latency=max(latency,(qa-q)*40+timing[key,qa])
                    joint[key,q]=latency
            eligible={k:[(q,v) for q,v in vals if q+joint[k,q]/40.<(q//50+1)*50] for k,vals in measured.items()}
            stale_drops=sum(len(seq)-len(eligible[k]) for k,seq in measured.items())
            scored=evaluate(measured,cut['cutoff'],refs,joint)
            first=[]
            for key,case in scored['outcomes']['measured_K12_rpc_projected_25hz']['cases'].items():
                signal=case['threat']
                if signal['outcome']=='confirmed':
                    q,ready,value=signal['first_alarm']; left,right=refs[key]['threat_window']
                    e=math.ceil(ready)+1
                    first.append({'id':key,'observed_at':q,'ready':ready,'earliest_E':e,'score':value,'window':[left,right],
                                  'E_before_loss_boundary':e<right,'observed_in_visible_window':left<=q<right})
            scored['first_alarm_cycle_checks']=first
            scored['shadow_stale_before_next_drive']=stale_drops
            scored['next_drive_guarded_summary']=evaluate(eligible,cut['cutoff'],refs,joint)['outcomes']['measured_K12_rpc_projected_25hz']['summary']
            scored['timing_scope']='stored original RPC' if mode==modes[0] else 'measured K0 on its original frames and projected K0 elsewhere, plus measured CPU readout'
            modes_out[mode]=scored
        results[name]={'calibration':cut,'frozen_original_cutoff':frozen,'runtime_scenarios':modes_out}
    return results


def profile_runtime(phase, phase_dir):
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    profile=Path(phase['model_meta']['model_card'])
    require(profile.resolve().is_relative_to(HERE) and sha256_file(profile)==phase['model_meta']['model_sha256'],'Frozen model fingerprint changed')
    with np.load(profile,allow_pickle=False) as data:
        projected={k:data['llmd_projected_'+k] for k in ('projection','center','whitening')}
        mean,sd=data['rnd_input_mean'],data['rnd_input_scale']
        target,predictor=rnd_networks(len(mean))
        for name,net in (('rnd_random_target',target),('rnd_predictor',predictor)):
            net.load_state_dict({k:torch.from_numpy(data[f'{name}_{k.replace(".","_")}']) for k in net.state_dict()})
    fit=(target,predictor,mean,sd,[])
    items=[]
    for key in ('T-537EBB74','T-63AB3B38','T-13097705'):
        folder=phase_dir/key
        ledger=json.loads((folder/'diagnostic-rpc.json').read_text())
        path=folder/'diagnostic-arrays.npz'
        require(sha256_file(path)==ledger['arrays_sha256'],'Readout tensor fingerprint changed')
        with np.load(path,allow_pickle=False) as d:
            for q,tok,obs in zip(d['query_step'],d['tokens'],d['observation'],strict=True):
                items.append((key,int(q),tok,obs))
    anchor={}; elapsed=[]; errors={'projected_llmd':[],'rnd_oe':[]}
    for key,q,tok,obs in items:
        start=perf_counter_ns()
        _,x,_=llmd_score(projected,tok[None])
        y=rnd_score(fit,obs[None])
        p=PhasePacket(q,q,float(x[0]),float(y[0]))
        if q%50==0:
            anchor[key]=p
        else:
            query_rise(anchor[key],p)
        elapsed.append((perf_counter_ns()-start)/1e6)
        for score,value in (('projected_llmd',x[0]),('rnd_oe',y[0])):
            source='llmd_projected' if score=='projected_llmd' else score
            expected=dict(phase['outputs'][source]['raw_per_episode'][key])[q]
            errors[score].append(float(abs(value-expected)/max(abs(expected),1e-12)))
    return {'measured_cpu_readout_ms_p50_p95_max':np.percentile(elapsed[1:],[50,95,100]).tolist(),
        'cold_first_ms':elapsed[0],'samples':len(elapsed),'max_relative_error_against_frozen_score':{k:max(v) for k,v in errors.items()},
        'contains':'CPU computation from saved first-step tokens and observation embedding through the actual risk packet'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    require(a.output.resolve().is_relative_to(HERE),'Outputs stay in the probe track')
    spec=json.loads(a.spec.read_text())
    phase_dir=HERE/'diagnostic-phase'
    plan_file=phase_dir/'diagnostic-prepared.json'
    phase_file=HERE/'diagnostic-phase-score.json'
    phase=json.loads(phase_file.read_text()); plan=json.loads(plan_file.read_text())
    require(phase['prepare_sha256']==sha256_file(plan_file),'Locked diagnostic bundle changed')
    ids={x['id'] for x in plan['items'] if x['role']=='test'}
    approved=read_jsonl(REFERENCES)
    refs={k:approved[k] for k in ids}
    registry=registered_inputs(TRAIN,allowlist(WHITE_LIST))
    require(len(refs)==40 and all(r['split']=='train' for r in refs.values()),'Evaluation is for the forty approved reviewed trajectories')
    gpu=HERE/'cuda-all-gate-v2'; cpu=HERE/'cpu-pregrasp-cohort-v1'
    sources={gpu:{'actual':0.,'actual_plus80':80.,'wall_zero_floor':0.},
             cpu:{'actual':0.,'separate_GPU_p95_plus80_scenario':263.15,'wall_zero_floor':0.}}
    approved_ids=set().union(*(set(json.loads((bundle/'score.json').read_text())['completed_batches']) for bundle in sources))
    episodes={x.id:x for x in open_inputs({k:registry[k] for k in approved_ids},TRAIN.parent)}
    source_evidence={d.name:inspect_source(d,refs,episodes,m) for d,m in sources.items()}
    overlap_file=HERE/'ace-one-extra-plan.json'
    overlap=json.loads(overlap_file.read_text())
    require(overlap['sources']['phase_score']==sha256_file(phase_file),'Issued tail receipts used different data')
    runtime=profile_runtime(phase,phase_dir)
    comparison=sweep_readout(phase,plan,refs,overlap,spec['comparison_grid'],phase_dir,runtime)
    dense=sweep_readout(phase,plan,refs,None,spec['stress_grid'],phase_dir,runtime)
    measured_k0=sweep_readout(phase,plan,refs,None,[465,488,499,510],phase_dir,runtime)
    density={}; held=[]
    for file in ('diagnostic-q50-gpu-score.json','diagnostic-q50-full-cal-score.json'):
        item=json.loads((HERE/file).read_text())['outputs']['llmd']
        held.append({k:item['raw_per_episode'][k] for k in refs})
        density[file]={'cutoff':item['calibration']['cutoff'],'paused':{k:item['support_proxy_timing'][f'{k}/paused_control_steps']['summary'] for k in ('matched_calibration_clock','all_observed_points')}}
    require(held[0]==held[1],'Threshold-density comparison needs identical held score trajectories')
    density['identical_held_score_curves']=len(held[0])
    write_json(a.output,{'schema':'tower-race3-near-horizon-probe-evidence/v1','primary':spec['primary'],'source_shadow_opportunities':source_evidence,
        'phase_grid_same_readout_comparison':comparison,'phase_stress_grid_separately_calibrated':dense,
        'k0_actual_queried_subset':{'off_grid_observations':[465,488,499,510],'anchor_source':'stock anchor receipt on the previously recorded clock',
                                   'comparisons':measured_k0},
        'fixed_threshold_density_audit':density,'real_cpu_packet_cost':runtime,
        'source_hashes':{str(path):sha256_file(path) for path in (a.spec,phase_file,plan_file,REFERENCES,overlap_file,gpu/'score.json',cpu/'score.json',Path(__file__))}})
    for label,value in comparison.items():
        measured=value['runtime_scenarios']['measured_original_rpc']
        q500=measured['fixed_control_prefix']['500']
        hits=measured['outcomes']['paused']['summary']
        print(label,'q500',q500['auc'],'threat',hits['threat']['recall']['numerator'],'loss',hits['loss']['recall']['numerator'],'FAR',hits['joint_false_alarm']['numerator'],flush=True)


if __name__=='__main__':
    main()
