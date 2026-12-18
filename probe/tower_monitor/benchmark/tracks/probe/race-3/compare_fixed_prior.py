#!/usr/bin/env python3
"""Compare the same fixed-prior token outputs across two real backends."""

import argparse
import json
from pathlib import Path

import numpy as np

from failure_baselines import PREPARED, llmd_full_score, llmd_full_train, read_results
from opportunities import HERE, require, sha256_file, write_json


def cosine(first, second):
    return np.sum(first*second,axis=-1) / (np.linalg.norm(first,axis=-1)*np.linalg.norm(second,axis=-1))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu",type=Path,required=True)
    p.add_argument("--gpu",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    require(a.output.resolve().is_relative_to(HERE),"Output stays in the probe track")
    plan=json.loads((a.gpu/PREPARED).read_text())
    require(sha256_file(a.cpu/PREPARED)==sha256_file(a.gpu/PREPARED),"Backends used a different observation manifest")
    cpu=read_results(a.cpu,plan)
    gpu=read_results(a.gpu,plan)
    shared=cpu.keys() & gpu.keys()
    require(shared,"Need measured repeats from both backends")
    fit=[k for k in sorted(shared) if cpu[k][0]["role"]=="fit"]
    require(len(fit)>=12,"Need the matching success fitting layouts to compare score drift")
    cpu_fit=llmd_full_train([cpu[k] for k in fit])
    gpu_fit=llmd_full_train([gpu[k] for k in fit])
    rows=[]
    for key in sorted(shared):
        row,c,pc,_=cpu[key]
        _,g,pg,_=gpu[key]
        require(pc["policy"]["stock"]["backend"]=="cpu" and pg["policy"]["stock"]["backend"]=="gpu",
                "Expected a CPU and GPU service receipt")
        require(all(x["observation_sha256"]==y["observation_sha256"] for x,y in zip(pc["replies"],pg["replies"],strict=True)),
                "Cannot compare device drift with different observation inputs")
        _, c_within, _=llmd_full_score(cpu_fit,c["tokens"])
        _, g_within, _=llmd_full_score(gpu_fit,g["tokens"])
        _, g_cross, _=llmd_full_score(cpu_fit,g["tokens"])
        _, c_cross, _=llmd_full_score(gpu_fit,c["tokens"])
        angles=cosine(c["tokens"].astype(np.float64),g["tokens"].astype(np.float64))
        rmse=np.sqrt(np.mean(np.square(c["tokens"]-g["tokens"]),axis=(1,2)))
        prefix=cosine(c["observation"].astype(np.float64),g["observation"].astype(np.float64))
        for i,q in enumerate(c["query_step"].tolist()):
            rows.append({"episode_id":key,"role":row["role"],"q":q,"observation_sha256":pc["replies"][i]["observation_sha256"],
                "token_cosine_min_median":np.percentile(angles[i],[0,50]).tolist(),"token_rmse":float(rmse[i]),
                "prefix_cosine":float(prefix[i]),"cpu_fit_on_cpu":float(c_within[i]),"gpu_fit_on_gpu":float(g_within[i]),
                "cpu_fit_on_gpu":float(g_cross[i]),"gpu_fit_on_cpu":float(c_cross[i])})
    independent=[x for x in rows if x["role"]!="fit"]
    percentiles=[0,50,95,100]
    aggregates={"episodes":len(shared),"observations":len(rows),
                "token_rms_drift":np.percentile([x['token_rmse'] for x in rows],percentiles).tolist(),
                "median_token_cosine":np.percentile([x['token_cosine_min_median'][1] for x in rows],percentiles).tolist(),
                "worst_token_cosine":np.percentile([x['token_cosine_min_median'][0] for x in rows],percentiles).tolist()}
    if independent:
        aggregates["cpu_model_gpu_over_cpu_score_ratio"]=np.percentile([r['cpu_fit_on_gpu']/r['cpu_fit_on_cpu'] for r in independent],percentiles).tolist()
        aggregates["gpu_model_cpu_over_gpu_score_ratio"]=np.percentile([r['gpu_fit_on_cpu']/r['gpu_fit_on_gpu'] for r in independent],percentiles).tolist()
    print(aggregates,flush=True)
    write_json(a.output,{"schema":"tower-race3-fixed-prior-device-parity/v1","percentiles":percentiles,"measurement":aggregates,
        "matching_fit_rollouts":fit,"rows":rows,"prepared_sha256":sha256_file(a.cpu/PREPARED),
        "traces":{k:{"cpu":cpu[k][3],"gpu":gpu[k][3]} for k in sorted(shared)}})


if __name__=="__main__":
    main()
