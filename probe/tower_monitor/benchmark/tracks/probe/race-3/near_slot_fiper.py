#!/usr/bin/env python3
"""Test matched-clock FIPER entropy using independent samples of upcoming wrist targets."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from ace_one_extra_plan import accepted_chunks
from arx_kinematics import WristPositions, calibrated_cell_widths, entropy_profile
from failure_baselines import PREPARED, causal_sum, maximal_cutoff, read_results
from fiper_functional import evaluate
from opportunities import HERE, REFERENCES, read_jsonl, require, sha256_file, write_json


def upcoming_entropy(draws, q, widths, wrist, front_slots=None):
    """Use only same-observation draws and absolute slots still in the active old plan."""
    if draws.ndim!=3 or len(draws)<2 or draws.shape[1:]!=(50,14):
        raise ValueError('Expected independent plans of fifty joint commands')
    limit=50 if front_slots is None else min(front_slots,50-q%50)
    # FK only the slots that enter this statistic. This is a CPU readout optimization.
    return float(entropy_profile(wrist(draws[:,:limit]),widths).mean())


def sizes_using_fit(plan, fk, times):
    paths=[]
    for row in plan['items']:
        if row['role']!='fit':
            continue
        known=accepted_chunks(row)
        q50=sorted({q//50*50 for q in times})
        paths.extend(fk(known[q]) for q in q50)
    require(len(paths)==24*len(q50),'Expected all successful fit layouts and active plans')
    return calibrated_cell_widths(np.concatenate(paths,axis=0))


def two_draw_clock(reply):
    first=reply['first_draw_ms']
    compute=reply['computed_draws_ms']
    token=reply['computed_tokens_ms']
    rpc=reply['client_wall_ms']
    extra=max(0.,rpc-compute-token)
    return token+first+(compute-first)/11+extra


def causal_available(qs, elapsed, cpu=0.):
    waits={}
    past=None
    for q in qs:
        current=q+max(0.,elapsed[q]+cpu)/40.
        combined=max(current,past) if past is not None else current
        waits[q]=(combined-q)*40.
        past=current
    return waits


def crossing_clock(scores, refs, table):
    positive={k for k,v in refs.items() if v['threat_window']}
    rows={}
    for key in sorted(positive):
        lo,hi=refs[key]['threat_window']
        inside=[q for q,v in scores[key] if lo<=q<hi]
        crossed=[q for q,v in scores[key] if lo<=q<hi and v>1.]
        arrived=[q for q in crossed if q+table[key,q]/40.<hi]
        earliest=[math.ceil(q+table[key,q]/40.)+1 for q in arrived]
        rows[key]={'in_window_q':inside,'in_window_crossed_q':crossed,'in_window_reply_q':arrived,
                   'projected_E_strictly_before_window_end':[e for e in earliest if e<hi]}
    return {'window_count':len(positive),'cases':rows,'n_observed':sum(bool(r['in_window_q']) for r in rows.values()),
        'n_crossed':sum(bool(r['in_window_crossed_q']) for r in rows.values()),'n_ready':sum(bool(r['in_window_reply_q']) for r in rows.values()),
        'n_projected_E':sum(bool(r['projected_E_strictly_before_window_end']) for r in rows.values())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    require(a.output.resolve().is_relative_to(HERE),'Outputs stay in the probe track')
    spec=json.loads(a.spec.read_text()); grid=spec['clock']
    phase_dir=HERE/'diagnostic-phase'
    manifest_file=phase_dir/PREPARED
    manifest=json.loads(manifest_file.read_text())
    score_file=HERE/'diagnostic-phase-score.json'
    original=json.loads(score_file.read_text())
    require(original['prepare_sha256']==sha256_file(manifest_file),'Original phase observations changed')
    source=read_results(phase_dir,manifest)
    layouts={name:{(r['selector'],r['layout']) for r in manifest['items'] if r['role']==name} for name in ('fit','calibration','test')}
    require(len(source)==76 and [len(x) for x in layouts.values()]==[24,12,37] and all(not x&y for k,x in layouts.items() for j,y in layouts.items() if k!=j),
            'Expected layout-disjoint process with fixed fit, calibration, and held test cohorts')
    fk=WristPositions()
    widths=sizes_using_fit(manifest,fk,grid)
    positive={k for k,v in source.items() if v[0]['role']=='calibration'}
    approved=read_jsonl(REFERENCES)
    refs={k:approved[k] for k,v in source.items() if v[0]['role']=='test'}
    require(all(r['split']=='train' for r in refs.values()),'Only approved development references are supported')
    rnd={k:[(q,dict(original['outputs']['rnd_oe']['raw_per_episode'][k])[q]) for q in grid] for k in positive|set(refs)}
    rnd=causal_sum(rnd,2)
    rnd_cut=maximal_cutoff([rnd[k] for k in positive],.10)
    method={spec['primary']:((0,1),spec['front_slots']),'second_pair_sensitivity':((2,3),spec['front_slots']),
            'two_true_draws_full_plan':((0,1),None),'twelve_true_draws_full_plan':(tuple(range(12)),None)}
    outputs={}
    for label,(indices,front) in method.items():
        entropy={}; measured_ms=[]; test_clocks={}
        for key in sorted(positive|set(refs)):
            _,data,ledger,_=source[key]
            captured={r['observed_at']:r for r in ledger['replies']}
            values=[]; wall={}; first_two={}
            for q in grid:
                proof=captured[q]
                samples=data[f'q{q:04d}']
                require(samples.shape==(12,50,14) and len(set(proof['action_draw_noise_sha256']))==12,'Independent real action draws missing')
                started=perf_counter_ns()
                score=upcoming_entropy(samples[list(indices)],q,widths,fk,front)
                measured_ms.append((perf_counter_ns()-started)/1e6)
                values.append((q,score))
                wall[q]=proof['client_wall_ms']
                first_two[q]=two_draw_clock(proof)
            entropy[key]=values
            if key in refs:
                test_clocks[key]=(wall,first_two)
        summed=causal_sum(entropy,2)
        ace_cut=maximal_cutoff([summed[k] for k in positive],.10)
        require(rnd_cut['cutoff']>0 and ace_cut['cutoff']>0,'Need both phase-positive thresholds')
        paired={k:[(q,min(v/rnd_cut['cutoff'],h/ace_cut['cutoff'])) for (q,v),(qa,h) in zip(rnd[k],summed[k],strict=True) if qa==q] for k in refs}
        require(all(len(paired[k])==len(grid) for k in paired),'Phase scores must share the same real clock')
        ms_quantiles=np.percentile(measured_ms[1:],[50,95]).tolist()
        true={(k,q):ms for k,(table,_) in test_clocks.items() for q,ms in causal_available(grid,table,ms_quantiles[0]).items()}
        hypothetical={(k,q):ms for k,(_,table) in test_clocks.items() for q,ms in causal_available(grid,table,ms_quantiles[1]+80.).items()}
        accurate=evaluate(paired,1.,refs,true)
        out={'rnd_success_band':rnd_cut,'ace_success_band':ace_cut,'readout_CPU_ms_p50_p95':ms_quantiles,
             'entropy':entropy,'original_K12_stored_RPC_and_measured_CPU_readout':accurate,
             'crossing_before_deadline_with_stored_K12':crossing_clock(paired,refs,true)}
        if len(indices)==2:
            projected=evaluate(paired,1.,refs,hypothetical)
            out['counterfactual_K2_estimate_full_transport_plus_80ms']=projected['outcomes']['measured_K12_rpc_projected_25hz']
            out['projected_K2_ready_ms_p50_p95']=np.percentile(list(hypothetical.values()),[50,95]).tolist()
            out['crossing_before_deadline_with_K2_estimate']=crossing_clock(paired,refs,hypothetical)
        outputs[label]=out
        m=accurate['outcomes']['paused']['summary']
        print(label,'q500',round(accurate['fixed_control_prefix']['500']['auc'],3),'paused threat',m['threat']['recall']['numerator'],
              'FAR',m['joint_false_alarm']['numerator'],'readout',ms_quantiles,'timely E',out.get('crossing_before_deadline_with_K2_estimate',{}).get('n_projected_E'),flush=True)
    write_json(a.output,{'schema':'tower-race3-near-slot-fiper-evidence/v1','primary':spec['primary'],'clock':grid,'layout_counts':{n:len(v) for n,v in layouts.items()},
        'phase_slots':{str(q):min(spec['front_slots'],50-q%50) for q in grid},'fit_only_cartesian_ACE_bin_widths_m':widths.tolist(),
        'decision':'Sum each channel across the current and previous reply. An alert requires both RND and ACE to exceed their thresholds.',
        'scope':'Layout-disjoint evaluation on approved development data. K2 values come from two actual independent draws inside each K12 reply. K2 latency is estimated from stored timing components.',
        'actual_commands_dispatched':0,
        'sources_sha256':{str(path):sha256_file(path) for path in (a.spec,manifest_file,score_file,REFERENCES,Path(__file__))},'outputs':outputs})


if __name__=='__main__':
    main()
