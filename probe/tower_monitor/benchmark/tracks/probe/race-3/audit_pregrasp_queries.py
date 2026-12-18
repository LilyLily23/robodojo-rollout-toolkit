#!/usr/bin/env python3
"""Match real pregrasp shadow replies to the plan and deadline already known at dispatch."""

import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path

import numpy as np

from arx_kinematics import WristPositions, acc_score
from opportunities import HERE, REFERENCES, TRAIN, WHITE_LIST, allowlist, open_inputs, read_jsonl, registered_inputs, require, sha256_file, write_json
from score_shadow import load_batch
from shadow_batch import PREP


def scenario(q, ms, e):
    arrival=q+ms/40.
    first=ceil(arrival)+1
    return {'service_assumption_ms':ms,'arrives_after_command':arrival,'earliest_E':first,'commands_to_known_closure_E':e-first,
            'can_change_at_or_before_closure':first<=e}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort',type=Path,required=True)
    p.add_argument('--same-route-score',type=Path,required=True)
    p.add_argument('--gpu-cost-reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    require(a.output.resolve().is_relative_to(HERE),'Evidence remains in the probe track')
    plan,data,anchors=load_batch(a.cohort)
    records=json.loads(a.same_route_score.read_text())
    gpu=json.loads(a.gpu_cost_reference.read_text())
    require(plan['suite']=='pregrasp' and len(data)==len(plan['ordered_cases'])==21,'The complete approved pregrasp cohort is required')
    require(records['inputs_sha256'][str(a.cohort/PREP)]==sha256_file(a.cohort/PREP),'Frozen OOF score used different observations')
    registry=registered_inputs(TRAIN,allowlist(WHITE_LIST))
    episodes={ep.id:ep for ep in open_inputs({key:registry[key] for key in data},TRAIN.parent)}
    refs=read_jsonl(REFERENCES)
    signals={method:{(p['id'],p['observed_at']):p for p in values['shadow_queries']}
             for method,values in records['routes'].items()}
    gpu_p50,gpu_p95=gpu['shadow_rpc_ms_min_p50_p95_max'][1:3]
    fk=WristPositions()
    outcomes=[]
    for key,points in data.items():
        ep=episodes[key]
        item=plan['ordered_cases'][key]
        inference=json.loads((a.cohort/key/'inference.json').read_text())
        current_stock={q['observed_at']:q for q in inference['rpc'] if q['query']['stream']=='rebuild'}
        for rpc,_,chunk in points:
            q=rpc['observed_at']
            evt=item['frozen_packets_by_observation'][str(q)]
            prior=evt['plan_reply_after_step']
            close=evt['next_closing_command']
            delta=q-prior
            require(prior<q<=prior+49 and evt['available_at']<=q and rpc['query']['stream']=='shadow-stock-noise'
                    and current_stock[prior]['noise_sha256']==rpc['noise_sha256'], 'Fresh proposal prior or immediate observation differs')
            start=ep.chunks[np.flatnonzero(ep.query==prior)[0]]
            xyz,fresh=fk(start),fk(chunk)
            old_index,new_index=close-prior-1,close-q-1
            wrist=0 if evt['side']=='left_wrist' else 1
            target=None
            if 0<=new_index<len(chunk) and 0<=old_index<len(start):
                change=(fresh[new_index,wrist]-xyz[old_index,wrist])*1000
                target={'signed_xyz_difference_mm':change.tolist(),'l2_mm':float(np.linalg.norm(change)),
                        'normalized_grip_difference':float(np.clip(chunk[new_index,12+wrist],0,1)-np.clip(start[old_index,12+wrist],0,1)),
                        'absolute_command_E':close}
            tests={'actual_CPU_cold_or_warm_RPC':scenario(q,rpc['client_ready_ms'],close),
                   'projected_GPU_p50':scenario(q,gpu_p50,close),
                   'projected_GPU_p95':scenario(q,gpu_p95,close),
                   'projected_GPU_p95_with_80ms_capture':scenario(q,gpu_p95+80,close)}
            row=refs[key]
            evidence={name:{'threat_score':r['threat_score'],'loss_score':r['loss_score'],
                             'threat_cutoff':r['threat_calibration_threshold'],'loss_cutoff':r['loss_calibration_threshold']}
                      for name,s in signals.items() if (r:=s.get((key,q))) is not None}
            outcomes.append({'id':key,'layout':[ep.selector,ep.layout],'label':row['target'],'terminal_failure':row['terminal_failure'],
                             'contact_threat_window':row['threat_window'],'q':q,'packet':evt,'exact_noise_fingerprint':rpc['noise_sha256'],
                             'action_overlap':{'steps':50-delta,'acc':acc_score(xyz,fresh,delta),'predicted_target_at_old_closure':target},
                             'actual_cpu_rpc_id':rpc['rpc_id'],'clock':tests,'oof_shadow_scores':evidence})
    counter=Counter()
    for row in outcomes:
        for method,clock in row['clock'].items():
            status='available' if clock['can_change_at_or_before_closure'] else 'late'
            counter[(method,row['label'],status)]+=1
    clocks={m:{label:{s:counter[m,label,s] for s in ('available','late')} for label in ('positive','negative','unknown')}
            for m in outcomes[0]['clock']}
    values=[x['action_overlap']['predicted_target_at_old_closure'] for x in outcomes if x['action_overlap']['predicted_target_at_old_closure']]
    shift=np.percentile([x['l2_mm'] for x in values],[25,50,75,95,100]).tolist()
    out={'schema':'tower-race3-pregrasp-true-causal-reference/v1','true_shadow_queries':len(outcomes),'distinct_layouts':len({tuple(x['layout']) for x in outcomes}),
         'parity_control_requests':len(anchors),'current_target_at_original_closure_shift_mm_p25_p50_p75_p95_max':shift,
         'per_packet_request_timing':clocks,'actual_actions_dispatched':0,'cases':outcomes,
         'sources':{str(path):sha256_file(path) for path in (a.cohort/PREP,a.same_route_score,a.gpu_cost_reference,TRAIN,REFERENCES)},
         'clock_contract':'Each exact observation follows its original packet. Actual CPU RPC is measured. GPU policy overhead comes from a separate archive-sensor cohort; projected earliest E keeps the stock clock running at 25 Hz.',
         'evidence_limit':'Changes in a sampled proposal at the closing command are conditional on the original recorded state. Whether a proposed change helps requires a paired rollout.'}
    write_json(a.output,out)
    print(len(outcomes),'queries','actual closing relative target shift p50/p95',shift[1],shift[3],clocks,flush=True)


if __name__=='__main__':
    main()
