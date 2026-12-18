#!/usr/bin/env python3
"""Time true independent π0.5 sampling when the observation is encoded once."""

import argparse
import json
from pathlib import Path

import numpy as np

from arx_kinematics import WristPositions, entropy_profile
from benchmark_action_draws import measure_batch, measure_sequential, timed
from diagnostic_policy import diagnostic_key, independent_draws
from initial_features import DiagnosticSampler, fingerprint
from opportunities import HERE, require, sha256_file, write_json
from race3_rpc import observation_digest
from run_diagnostics import PREPARED, obs_pack
from shared_observation_sampler import SharedObservationSampler


def verified_inputs(folder, specified, stock):
    prepared=folder/PREPARED
    manifest=json.loads(prepared.read_text())
    require(manifest['suite']=='lossless-live-camera' and len(manifest['items'])==1,'Expected the approved lossless observation evidence')
    trial,=manifest['items']
    path=folder/trial['id']
    proof=path/'diagnostic-rpc.json'
    ledger=json.loads(proof.read_text())
    require(ledger['item']==trial and len(trial['queries'])==len(ledger['replies']),'Observation receipts differ from prepared raw input')
    output=[]
    noise_evidence={}
    backend=stock.capture_info()['backend']
    for observation, original in zip(trial['queries'],ledger['replies'],strict=True):
        q=observation['q']
        if q not in specified:
            continue
        raw=path/observation['file']
        require(sha256_file(raw)==observation['sha256'],'Observation bytes changed')
        encoded=stock._encode_observation(obs_pack(raw,True))
        require(observation_digest(encoded)[0]==observation['original_live_observation'],'Original robot/camera request changed')
        key=diagnostic_key(trial['policy_seed'],q)
        draws=list(independent_draws(key,24,stock.capture_info()['native_action_dim']))
        hashes=[fingerprint(x) for _,x in draws]
        require(len(set(hashes))==len(draws),'All draws need separate priors')
        equal=hashes==original['action_draw_noise_sha256']
        require(backend!='gpu' or equal,'Independently sampled prior hashes differ from the matched GPU source')
        noise_evidence[str(q)]={'on_test_device':hashes,'matches_archived_gpu':equal}
        output.append((q,key,encoded,draws))
    require({v[0] for v in output}==set(specified),'A requested genuine raw observation is missing')
    return output,{'prepared_sha256':sha256_file(prepared),'original_diagnostic_receipt_sha256':sha256_file(proof),'draw_prior_hashes':noise_evidence}


def comparison(ref,candidate,fk,widths):
    ref_xyz,candidate_xyz=fk(ref),fk(candidate)
    return {'wrist_slot_mm_p50_p95_max':np.percentile(np.linalg.norm(ref_xyz-candidate_xyz,axis=-1)*1000,[50,95,100]).tolist(),
            'max_abs_action_difference':float(np.abs(ref-candidate).max()),
            'reference_ace_bits':float(entropy_profile(ref_xyz,widths).mean()), 'candidate_ace_bits':float(entropy_profile(candidate_xyz,widths).mean())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--q',nargs='+',type=int,default=(450,485,488,490,491,495,499,510))
    p.add_argument('--k',nargs='+',type=int,choices=(2,8,12,24),default=(2,8,12,24))
    p.add_argument('--device',choices=('cpu','gpu'),default='gpu')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    require(a.output.resolve().is_relative_to(HERE),'Output stays in probe race-3')
    from server import make_model

    stock=make_model()
    require(stock.capture_info()['backend']==a.device,'Unexpected device for cache benchmark')
    inputs,source=verified_inputs(a.raw,a.q,stock)
    shared=SharedObservationSampler(stock)
    unshared=DiagnosticSampler(stock._sampler)
    calibration=json.loads(a.calibration.read_text())
    sizes=np.asarray(calibration['ace_meta']['calibration_xyz_cell_width_m'])
    fk=WristPositions()
    q,key,observation,draws=inputs[0]
    (expected_tokens,expected_prefix),cold_standard=timed(unshared.latent,observation,key)
    results={}
    for k in sorted(set(a.k)):
        prepared=draws[:k]
        _,cold_serial=timed(measure_sequential,stock,observation,prepared)
        _,cold_batch=timed(measure_batch,stock,observation,prepared)
        (initial,tokens,prefix),cold_shared=timed(shared,observation,prepared,unshared.noise)
        require(initial.shape==(k,50,14) and tokens.shape==expected_tokens.shape and prefix.shape==expected_prefix.shape,'Unexpected fused-output geometry')
        print('K',k,'cold ms',cold_serial,cold_batch,cold_shared,'max fixed-token',np.max(np.abs(tokens-expected_tokens)),flush=True)
        local=[]
        for q,key,obs,priors in inputs:
            selected=priors[:k]
            serial,serial_time=timed(measure_sequential,stock,obs,selected)
            batch,batch_time=timed(measure_batch,stock,obs,selected)
            (latent,context),latent_time=timed(unshared.latent,obs,key)
            (fast,fast_latent,fast_context),fast_time=timed(shared,obs,selected,unshared.noise)
            evidence={'q':q,'serial_action_ms':serial_time,'separate_fixed_features_ms':latent_time,'native_batch_actions_ms':batch_time,
                      'shared_prefix_actions_and_fixed_features_ms':fast_time,
                      'token_max_abs_difference':float(np.abs(latent-fast_latent).max()),'prefix_max_abs_difference':float(np.abs(context-fast_context).max()),
                      'shared_vs_serial':comparison(serial,fast,fk,sizes),'shared_vs_original_batch':comparison(batch,fast,fk,sizes)}
            print(q,k,round(serial_time,1),round(batch_time,1),round(fast_time,1),evidence['token_max_abs_difference'],flush=True)
            local.append(evidence)
        results[str(k)]={'rows':local,'cold_ms':{'serial':cold_serial,'batch':cold_batch,'shared_with_features':cold_shared},
                         'warm_p50_ms':{key:float(np.median([row[key] for row in local])) for key in
                         ('serial_action_ms','separate_fixed_features_ms','native_batch_actions_ms','shared_prefix_actions_and_fixed_features_ms')}}
    write_json(a.output,{'schema':'tower-race3-shared-observation-policy-timing/v1','device':a.device,'source':source,
        'calibration_sha256':sha256_file(a.calibration),'separate_feature_cold_ms':cold_standard,
        'timing':'Model, image input transformations and output unpacking measured separately from sensor transport and RPC. Source original noise bytes checked for all samples.',
        'action_execution':False,'results':results})


if __name__=='__main__':
    main()
