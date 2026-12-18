#!/usr/bin/env python3
"""Measure native batched and serial π0.5 draws with identical camera input and prior arrays."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.stats import spearmanr

from arx_kinematics import WristPositions, entropy_profile
from diagnostic_policy import diagnostic_key, independent_draws
from failure_baselines import read_results
from initial_features import fingerprint
from opportunities import HERE, require, sha256_file, write_json
from race3_rpc import observation_digest
from run_diagnostics import PREPARED, obs_pack
from score_ace_stability import calibration
from contract import canonical_chunk


def measure_sequential(stock, encoded, draws):
    chunks=[]
    for key, noise in draws:
        actions, _, _ = stock._sampler.infer(encoded, key, hidden=False, noise=noise)
        chunks.append(canonical_chunk(stock._unpack_actions(actions)))
    return np.stack(chunks)


def measure_batch(stock, encoded, draws):
    import jax
    import jax.numpy as jnp
    from openpi.models import model

    policy=stock._sampler.policy
    copied=jax.tree.map(lambda value: value,encoded)
    transformed=policy._input_transform(copied)
    prepared=jax.tree.map(lambda value: jnp.asarray(value)[None,...],transformed)
    observation=model.Observation.from_dict(prepared)
    count=len(draws)
    broadcast=jax.tree.map(lambda value: jnp.broadcast_to(value,(count,*value.shape[1:])), observation)
    key=jax.random.split(draws[0][0])[1]
    noise=np.concatenate([part[1] for part in draws],axis=0)
    block=np.asarray(policy._sample_actions(key,broadcast,noise=jnp.asarray(noise),**policy._sample_kwargs))
    state=np.asarray(prepared["state"][0])
    actions=[]
    for individual in block:
        action=policy._output_transform({"state":state,"actions":individual})["actions"]
        actions.append(canonical_chunk(stock._unpack_actions(action)))
    return np.stack(actions)


def timed(function,*args):
    start=perf_counter_ns()
    result=function(*args)
    return result,(perf_counter_ns()-start)/1e6


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--k",type=int,nargs="+",choices=(8,12,24),default=(8,12,24))
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    require(a.output.resolve().is_relative_to(HERE),"Batch benchmark output must remain in race-3")
    manifest=json.loads((a.raw/PREPARED).read_text())
    observed=read_results(a.raw,manifest)
    require(len(observed)==1 and manifest["suite"]=="lossless-live-camera","Use the authenticated raw-camera cohort")
    widths=calibration(a.calibration)
    fk=WristPositions()
    from server import make_model

    stock=make_model()
    require(stock.capture_info()["backend"]=="gpu","Compare GPU execution times on the reserved local card")
    key,(row,arrays,ledger,hashes)=next(iter(observed.items()))
    inputs=[]
    for q, reply in zip(row["queries"],ledger["replies"],strict=True):
        qstep=q["q"]
        if qstep not in (450,485,488,490,491,495,499,510):
            continue
        path=a.raw/key/q["file"]
        require(sha256_file(path)==q["sha256"],"Observation file changed")
        raw=stock._encode_observation(obs_pack(path,True))
        require(observation_digest(raw)[0]==q["original_live_observation"],"Changed raw control state")
        rng=diagnostic_key(row["policy_seed"],qstep)
        draws=list(independent_draws(rng,24,stock.capture_info()["native_action_dim"]))
        require([fingerprint(noise) for _,noise in draws]==reply["action_draw_noise_sha256"],"Benchmark changed the actual noise arrays")
        inputs.append((qstep,raw,draws,arrays[f"q{qstep:04d}"]))
    q, observation, draws, _=inputs[0]
    _, warm_serial=timed(measure_sequential,stock,observation,draws[:2])
    ks=tuple(sorted(set(a.k)))
    warm_batch={k:timed(measure_batch,stock,observation,draws[:k])[1] for k in ks}
    print("compile plus warm-up ms",warm_serial,warm_batch,flush=True)
    rows=[]
    for index,(q, observation, draws, previous) in enumerate(inputs):
        for k in ks:
            measured={}
            order=(measure_sequential,measure_batch) if index%2==0 else (measure_batch,measure_sequential)
            for fn in order:
                measured[fn]=timed(fn,stock,observation,draws[:k])
            serial, serial_ms=measured[measure_sequential]
            batch, batch_ms=measured[measure_batch]
            serial_xyz, batch_xyz=fk(serial),fk(batch)
            drift=np.linalg.norm(serial_xyz-batch_xyz,axis=-1)*1000
            h_serial=float(entropy_profile(serial_xyz,widths).mean())
            h_batch=float(entropy_profile(batch_xyz,widths).mean())
            rows.append({"q":q,"K":k,"serial_ms":serial_ms,"batch_ms":batch_ms,"speedup":serial_ms/batch_ms,
                         "serial_vs_previous_rpc_action_max_abs":float(np.abs(serial-previous[:k]).max()),
                         "native_batch_to_serial_mm_p50_p95_max":np.percentile(drift,[50,95,100]).tolist(),
                         "serial_entropy_bits":h_serial,"native_batch_entropy_bits":h_batch})
            print(q,k,round(serial_ms,1),round(batch_ms,1),round(float(np.percentile(drift,95)),4),flush=True)
    aggregate={}
    for k in ks:
        chosen=[r for r in rows if r["K"]==k]
        corr=spearmanr([r["serial_entropy_bits"] for r in chosen],[r["native_batch_entropy_bits"] for r in chosen]).statistic
        aggregate[str(k)]={"serial_ms_p50_p95":np.percentile([r["serial_ms"] for r in chosen],[50,95]).tolist(),
            "native_batch_ms_p50_p95":np.percentile([r["batch_ms"] for r in chosen],[50,95]).tolist(),
            "speedup_median":float(np.median([r["speedup"] for r in chosen])),"entropy_rank_correlation":float(corr) if np.isfinite(corr) else None}
    write_json(a.output,{"schema":"tower-race3-native-action-batch-v1","archive_id":key,"source_receipt_hashes":hashes,
        "included_timing":"model compute plus input/output transforms and joint unpacking in one process",
        "action_execution":False,"initial_compile_ms":{"serial":warm_serial,"batch":warm_batch},
        "fixed_observation_datasets_sha256":{str(d/PREPARED):sha256_file(d/PREPARED) for d in (a.raw,a.calibration)},
        "calibration_cell_width_m":widths.tolist(),"per_observation":rows,"aggregate":aggregate})


if __name__=="__main__":
    main()
