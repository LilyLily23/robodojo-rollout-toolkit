#!/usr/bin/env python3
"""Use one successful reference rollout per layout to test archived pooled novelty."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from opportunities import HERE, REFERENCES, TRAIN, WHITE_LIST, allowlist, open_inputs, read_jsonl, registered_inputs, require, sha256_file, write_json
from captures import ARCHIVE
from failure_baselines import central_channels, maximal_cutoff, prefix_evaluate, score_case, case_summary
from run_diagnostics import archive_cohorts


PENALTY=.12


def fit(batches):
    # Every fitting episode has the same total weight even when it has more q50 calls.
    values=np.concatenate(batches,axis=0).astype(np.float64)
    w=np.concatenate([np.full(len(x),1/(len(batches)*len(x))) for x in batches])
    center=w@values
    x=values-center
    covariance=(w[:,None]*x).T@x
    v=np.trace(covariance)/len(center)
    covariance=(1-PENALTY)*covariance + (PENALTY*v+1e-6)*np.eye(len(center))
    factor=cholesky(covariance,lower=True)
    return center, factor


def score(rows,model):
    center,scale=model
    whitened=solve_triangular(scale,(rows-center).T,lower=True)
    return np.square(whitened).sum(axis=0)


def gather(ep,model,skip):
    return list(zip(ep.query[skip:].tolist(),score(ep.hidden[skip:],model).tolist(),strict=True))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    require(a.output.resolve().is_relative_to(HERE),"Output must stay in race-3")
    allowed=allowlist(WHITE_LIST)
    inputs=registered_inputs(TRAIN,allowed)
    cohorts=archive_cohorts(allowed,inputs)
    fit_set=open_inputs(cohorts["fit"],ARCHIVE.parent)
    cal_set=open_inputs(cohorts["calibration"],ARCHIVE.parent)
    test=open_inputs({key:r for key,r in inputs.items() if r["signals"]["policy_hidden"]},TRAIN.parent)
    references={k:r for k,r in read_jsonl(REFERENCES).items() if any(ep.id==k for ep in test)}
    exclude=[{x.layout_key for x in pool} for pool in (fit_set,cal_set,test)]
    require(all(not x & y for i,x in enumerate(exclude) for y in exclude[i+1:]),"Pooled reference shares held layout")
    raw=fit([ep.hidden[1::2] for ep in fit_set])
    fixed={ep.id:gather(ep,raw,1) for ep in test}
    cal_points={ep.id:gather(ep,raw,1) for ep in cal_set}
    full_cutoff=maximal_cutoff(cal_points.values(),.10)
    aligned=central_channels(fixed,references)["rows"]
    thresholds={ch:{"threshold":full_cutoff["cutoff"]} for ch in ("threat","loss")}
    if full_cutoff["cutoff"] is None:
        raise ValueError("Unable to select finite clamped positive-only threshold")
    all_cases={k:score_case(ref,aligned[k],thresholds) for k,ref in references.items()}
    metrics={}
    for horizon in (250,450,500,550,600,650):
        partial=[cal_points[ep.id] for ep in cal_set if ep.steps>=horizon]
        best=maximal_cutoff(partial,.10,budget=horizon)
        metrics[str(horizon)]=prefix_evaluate(fixed,references,best,horizon)|{"calibration":best}
    write_json(a.output,{"schema":"tower-race3-pooled-positive-only-baseline/v1",
        "evidence":"mean pooled final denoising capture, Mahalanobis over 1024 features, no contrast/failure fitting",
        "input_sha256":{str(x):sha256_file(x) for x in (TRAIN,REFERENCES,ARCHIVE,WHITE_LIST)},
        "calibration_layouts":sorted(exclude[1]),"fit_layouts":sorted(exclude[0]),"fitting_successes":[ep.id for ep in fit_set],
        "calibration_successes":[ep.id for ep in cal_set],"covariance_shrinkage":PENALTY,"common_prefix":metrics,
        "full_episode_threshold":full_cutoff,"signal_by_q":fixed,"event_timing":case_summary(references,all_cases)})
    print({name:(m['auc'],m['alerted_failures'],m['alerted_passes']) for name,m in metrics.items()})


if __name__=="__main__":
    main()
