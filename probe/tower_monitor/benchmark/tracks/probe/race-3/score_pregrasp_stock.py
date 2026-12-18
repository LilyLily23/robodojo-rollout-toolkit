#!/usr/bin/env python3
"""Compare same-noise and independent π0.5 candidates with the currently issued plan."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from arx_kinematics import WristPositions, acc_score
from opportunities import HERE, TRAIN, WHITE_LIST, allowlist, open_inputs, registered_inputs, require, sha256_file, write_json
from race3_rpc import pair_digest
from readout import scorer
from score_shadow import score_order


def read(bundle, cell, expected):
    prep=bundle/'prepared.json'
    receipt=bundle/'inference.json'
    plan=json.loads(prep.read_text())
    result=json.loads(receipt.read_text())
    evidence=bundle/'reconstructed-shadow.npz'
    require(plan['id']==cell['id'] and result['id']==cell['id'] and result['prepared_sha256']==sha256_file(prep) and
            result['output_sha256']==sha256_file(evidence) and result['live_policy']['explicit_noise'], 'Readout provenance changed')
    with np.load(evidence,allow_pickle=False) as emitted:
        rows={q:(chunk,hidden,point) for q,chunk,hidden,point in zip(emitted['query_step'].tolist(),emitted['chunks'],emitted['hidden'],result['rpc'],strict=True)}
    for q,(chunk,hidden,point) in rows.items():
        standard = q in cell['stock_q_anchor']
        require(point['observed_at']==q and point['action_discarded'] and point['query']['stream']==('rebuild' if standard else expected) and
                point['pair_sha256']==pair_digest(point['query'],chunk,hidden), 'Proposal was not captured as observation-only')
    return rows, {'receipt':sha256_file(receipt),'prepared':sha256_file(prep),'action_hidden':sha256_file(evidence)}


def overlap(old_xyz,new_xyz,cut):
    paired=new_xyz[:50-cut]-old_xyz[cut:]
    distance=np.linalg.norm(paired,axis=-1)*1000
    return {'overlap_steps':50-cut,'acc':acc_score(old_xyz,new_xyz,cut),
            'cartesian_diff_mm_p50_p95_max_by_wrist':np.percentile(distance,[50,95,100],axis=0).tolist()}


def motion_target(q, action, archived, fk, e):
    index=e-q-1
    if index<0 or e<1 or e>len(archived) or index>=len(action):
        return None
    pose=fk(action[index])
    delta=pose-fk(archived[e-1])
    return {'compare_archived_E':e,'aligned_proposal_slot_zero_based':index,
            'position_delta_mm_by_wrist':(delta*1000).tolist(),'l2_mm_by_wrist':(np.linalg.norm(delta,axis=-1)*1000).tolist(),
            'normalized_grip_delta':(np.clip(action[index,12:],0,1)-np.clip(archived[e-1,12:],0,1)).tolist()}


def timing(q, measured, spec, action, archived, fk):
    out={}
    for overhead in (0,60,80):
        e=math.ceil(q+(measured+overhead)/40)+1
        out[str(overhead)]={'earliest_possible_E':e,'remaining_before_stock_close_E549':spec['nominal_next_close_command']-e,
                            'steps_before_last_measured_teacher_success_E551':max(spec['teacher_successful_E'])-e,
                            'candidate_vs_archive_at_that_step':motion_target(q,action,archived,fk,e)}
    return out


def frozen_heads(path, key):
    report=json.loads(path.read_text())
    fold,=[x for x in report['folds'] if key in x['test_ids']]
    heads={}
    for name in ('current-hidden__front50','current-change__front100','hidden-peak__front50'):
        record=fold['models'][name]
        card=Path(record['path'])
        require(sha256_file(card)==record['sha256'],'Frozen held-layout readout changed')
        loaded=json.loads(card.read_text())
        heads[name]=(tuple(scorer(loaded[k]) for k in ('threat','loss')),loaded['calibration'])
    return fold['fold'],heads


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec',type=Path,required=True)
    p.add_argument('--stock',type=Path,required=True)
    p.add_argument('--shadow',type=Path,required=True)
    p.add_argument('--probe',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    require(a.output.resolve().is_relative_to(HERE),'Output stays within probe race-3')
    spec=json.loads(a.spec.read_text())
    gate=Path(spec['pregrasp_gate_evidence'])
    packet=json.loads(gate.read_text())['study']['packet']['named_cases'][spec['id']]['earliest_approach_query']
    require(packet['observed_at']==spec['packet_observed_at'] and packet['available_at']==spec['packet_available_at'] and
            packet['next_closing_command']==spec['nominal_next_close_command'] and packet['actual_E'] is None, 'The frozen gate changed')
    key=spec['id']
    registry=registered_inputs(TRAIN,allowlist(WHITE_LIST))
    ep,=open_inputs({key:registry[key]},TRAIN.parent)
    stock, stock_hashes=read(a.stock,spec,'shadow-stock-noise')
    shadow, shadow_hashes=read(a.shadow,spec,'shadow')
    start=spec['last_issued_stock_q']
    baseline=ep.chunks[np.flatnonzero(ep.query==start)[0]]
    primary=np.concatenate(ep.chunks,axis=0)[:ep.steps]
    fk=WristPositions()
    fold,models=frozen_heads(a.probe,key)
    origin_nonce=stock[start][2]['noise_sha256']
    require(shadow[start][2]['noise_sha256']==origin_nonce,'The original active plan prior differs')
    output={}
    for q in spec['observations']:
        one,two=stock[q],shadow[q]
        require(one[2]['encoded_observation_sha256']==two[2]['encoded_observation_sha256'] and
                one[2]['noise_sha256']==origin_nonce and two[2]['noise_sha256']!=origin_nonce, 'Does not isolate a paired prior change')
        result={}
        for label,(chunk,hidden,reply) in (('same_stock_prior',one),('independent_shadow_prior',two)):
            measured=reply['client_ready_ms']
            scores={}
            for name,(heads,thresholds) in models.items():
                t,l=score_order(heads,ep,hidden,chunk,q)
                scores[name]={'threat':t,'loss':l,'threat_crossing':t>thresholds['threat']['threshold'],
                              'loss_crossing':l>thresholds['loss']['threshold']}
            result[label]={'receipt':reply,'overlap_with_archived_q500':overlap(fk(baseline),fk(chunk),q-start),
                'overlap_with_rebuilt_q500':overlap(fk(stock[start][0]),fk(chunk),q-start),
                'prior_slot_aligned_target_E549':motion_target(q,chunk,primary,fk,spec['nominal_next_close_command']),
                'head_results':scores,'hindsight_control_timing':timing(q,measured,spec,chunk,primary,fk)}
        result['paired_action_max_abs']=float(np.max(np.abs(one[0]-two[0])))
        output[str(q)]=result
        print(q, [(name,round(x['receipt']['client_ready_ms'],1),x['hindsight_control_timing']['80']['earliest_possible_E'])
               for name,x in result.items() if isinstance(x,dict)],flush=True)
    sources={'spec':sha256_file(a.spec),'pregrasp_gate':sha256_file(gate),'probe':sha256_file(a.probe),'stock':stock_hashes,'shadow':shadow_hashes}
    write_json(a.output,{'schema':'tower-race3-pregrasp-stock-rpc-evidence/v1','path':'reconstructed compressed accepted three-camera observations',
        'frozen_gate':packet,'fold':fold,'teacher_only_deadline_E':max(spec['teacher_successful_E']),
        'source_anchors':{str(q):stock[q][2]['parity'] for q in spec['stock_q_anchor']},
        'by_observation':output,'branch_executed':False,'sources_sha256':sources})


if __name__=='__main__':
    main()
