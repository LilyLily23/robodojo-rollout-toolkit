#!/usr/bin/env python3
"""Verify discarded and executed π0.5 plans at an identical physical cut."""

import argparse
import json
from pathlib import Path

import numpy as np

from arx_kinematics import WristPositions, acc_score
from audit_anchor import actual_state, compare, qclock, stamped
from live_driver import command_matrix
from opportunities import HERE, require, sha256_file, write_json


def load(folder):
    path=folder/'live-audit.json'
    ledger=json.loads(path.read_text())
    stamped(folder,ledger['files'])
    records,chunks,hiddens,timing=qclock(folder,ledger)
    with np.load(folder/'traj.npz',allow_pickle=False) as arr:
        commands=command_matrix(arr)
    return ledger, records, chunks, hiddens, timing, commands, sha256_file(path)


def actual_request(records, cut, stream):
    matches=[i for i,r in enumerate(records) if r['observed_at']==cut and r['query']['stream']==stream]
    require(len(matches)==1,f'Expected exactly one {stream} RPC at q={cut}')
    return matches[0]


def summarize(verdict):
    return {'terminal':verdict['real_verdict']['verdict'],'steps':verdict['steps'],'natural_end':verdict['episode_end'],
            'executed_rpc_count':sum(r['executed_count']>0 for r in verdict['query_summaries']),
            'sum_rpc_ms':sum(r['client_ready_ms'] for r in verdict['query_summaries'])}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shadow-run',type=Path,required=True)
    p.add_argument('--execution-run',type=Path,required=True)
    p.add_argument('--q',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    require(a.output.resolve().is_relative_to(HERE),'Output stays within probe race-3')
    q=a.q
    replay, rr,rc,rh,rt,rcommands, rs=load(a.shadow_run)
    drive, dr,dc,dh,dt,dcommands, ds=load(a.execution_run)
    require(q>=1 and replay['mode']=='archive-replay' and drive['mode']=='archive-replan' and replay['identity']==drive['identity']
            and replay['source_acceptance']['sha256']==drive['source_acceptance']['sha256'], 'Expected one locked archived identity with two run modes')
    ri=actual_request(rr,q,'shadow-stock-noise'); di=actual_request(dr,q,'branch-stock-noise')
    require(rr[ri]['action_discarded'] and rr[ri]['executed_count']==0 and dr[di]['executed_count']>0 and
            rr[ri]['noise_sha256']==dr[di]['noise_sha256'] and rr[ri]['explicit_noise'] and dr[di]['explicit_noise'], 'Evidence failed explicit-prior or intervention isolation')
    past=actual_request(rr,q//50*50,'rebuild')
    require(rr[past]['noise_sha256']==rr[ri]['noise_sha256'],'The repeated prior differs from the original stock index')
    paths=[a.shadow_run/'raw-queries'/f'obs-{q:04d}.npz',a.execution_run/'raw-queries'/f'obs-{q:04d}.npz']
    with np.load(paths[0],allow_pickle=False) as s, np.load(paths[1],allow_pickle=False) as r:
        require(set(s.files)==set(r.files),'The raw schema differs')
        raw_diff={key:float(np.max(np.abs(s[key].astype(np.float64)-r[key]))) if s[key].dtype.kind in 'uif' else bool(np.any(s[key]!=r[key]))
                  for key in s.files}
    command_error=np.max(np.abs(rcommands[:q]-dcommands[:q]))
    state=compare(actual_state(a.shadow_run,replay['steps']),actual_state(a.execution_run,drive['steps']),q)
    shared=min(len(rcommands),len(dcommands))
    differs=np.flatnonzero(np.any(rcommands[:shared]!=dcommands[:shared],axis=1))
    e=int(differs[0]+1) if len(differs) else None
    require(e==drive['first_changed_command_step'],'Witnessed first change disagrees with branch ledger')
    fk=WristPositions()
    span=max(0,50-q%50)
    shape_error=np.linalg.norm(fk(rc[ri])-fk(dc[di]),axis=-1)*1000
    delta_at_e=None if e is None else fk(dcommands[e-1])-fk(rcommands[e-1])
    exact_hash=rr[ri]['encoded_observation_sha256']==dr[di]['encoded_observation_sha256']
    info_match={k:replay['policy']['stock'][k]==drive['policy']['stock'][k] for k in ('checkpoint_sha256','backend','jax_version','jaxlib_version','tokenizer_sha256','policy_sha256')}
    prepared={'schema':'tower-race3-same-noise-live-pair/v1','observed_at':q,'actual_E':e,
        'matching':{'physical_state':state,'issued_prefix_max_abs_error':float(command_error),'raw_npz_sha256':[sha256_file(path) for path in paths],
                    'raw_per_field_max_abs_error':raw_diff,'encoded_observation_sha_equal':exact_hash,
                    'relative_raw_frame_equality':not any(raw_diff.values()),'stock_model_match_fields':info_match,
                    'shared_noise_sha256':rr[ri]['noise_sha256']},
        'paired_plan':{'max_abs_action_diff':float(np.max(np.abs(rc[ri]-dc[di]))),'same_slot_wrist_diff_mm_p50_p95_max':np.percentile(shape_error,[50,95,100],axis=0).tolist(),
                       'hidden_cosine':float(rh[ri]@dh[di]/np.linalg.norm(rh[ri])/np.linalg.norm(dh[di])),
                       'archived_issued_plan_overlap_steps':span,'acc_against_actual_stock_plan':acc_score(fk(rcommands[q//50*50:q//50*50+50]),fk(dc[di]),q%50)},
        'first_wrist_delta_mm':None if delta_at_e is None else (delta_at_e*1000).tolist(),
        'shadow':summarize(replay)|{'request':rr[ri],'prior_command_to_readout_ms':(rr[ri]['validated_monotonic_ns']-rt[q-1,2])/1e6},
        'execution':summarize(drive)|{'request':dr[di],'prior_command_to_readout_ms':(dr[di]['validated_monotonic_ns']-dt[q-1,2])/1e6,
            'prior_command_to_first_changed_ms':None if e is None else (dt[e-1,1]-dt[q-1,2])/1e6},
        'upload_sha256':{'shadow_audit':rs,'execution_audit':ds}}
    write_json(a.output,prepared)
    print(f'q={q} E={e} strict={state["strict_state_match"]} raw={not any(raw_diff.values())} encoded={exact_hash}',flush=True)


if __name__=='__main__':
    main()
