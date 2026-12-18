#!/usr/bin/env python3
"""Check finite sample ACE stability on identical captured observations."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from arx_kinematics import WristPositions, calibrated_cell_widths, entropy_profile
from failure_baselines import PREPARED, read_results
from opportunities import HERE, sha256_file, write_json


def calibration(bundle):
    manifest=json.loads((bundle/PREPARED).read_text())
    items=read_results(bundle,manifest)
    fk=WristPositions()
    successful=[]
    for key,(row, info, _,_) in items.items():
        if row["role"]!="calibration":
            continue
        for q in row["queries"]:
            sample=info.get(f"q{q['q']:04d}")
            if sample is not None:
                successful.append(fk(sample).reshape(-1,2,3))
    if not successful:
        raise ValueError("Need action draws from disjoint successful calibration episodes to estimate Cartesian bins")
    return calibrated_cell_widths(np.concatenate(successful))


def repeat_test(collection,widths,inject_ks):
    standardized=[]
    initialized=[]
    for i,(name,q,sample,wall,server_ms) in enumerate(collection):
        total=len(sample)
        rng=np.random.default_rng(17003+i)
        full=float(entropy_profile(sample,widths).mean())
        raw={"id":name,"q":q,"n_total":total,"entropy_k_all_bits":full,"true_draw_rpc_ms":wall,"extra_draw_compute_ms":server_ms,"k":{}}
        first=[]
        for k in (v for v in inject_ks if v < total):
            pfirst=float(entropy_profile(sample[:k],widths).mean())
            d=[float(entropy_profile(sample[rng.choice(total,k,replace=False)],widths).mean()) for _ in range(96)]
            raw["k"][str(k)]={"first_k_bits":pfirst,"random_subset_p05_p50_p95_bits":np.percentile(d,[5,50,95]).tolist(),
                               "first_k_div_log2":float(pfirst/np.log2(k)),"bias_subset_mean_minus_all_bits":float(np.mean(d)-full)}
            first.append((k,(pfirst,d)))
        standardized.append(raw)
        initialized.append((full,first))
    if len(standardized)<3:
        raise ValueError("Need at least three real sampled observations")
    stability={}
    for k in inject_ks:
        pairs=[(full,*dict(v)[k]) for full,v in initialized if k in dict(v)]
        if len(pairs)>=3:
            full, initial, random = zip(*pairs, strict=True)
            corr=spearmanr(full,initial).statistic
            random_corr=np.array([spearmanr(full, draw).statistic for draw in np.array(random).T])
            finite_corr=random_corr[np.isfinite(random_corr)]
            stability[str(k)]={"comparable_observations":len(pairs),"spearman_vs_full_k":float(corr) if np.isfinite(corr) else None,
                              "random_subset_spearman_p05_p50_p95":np.percentile(finite_corr,[5,50,95]).tolist() if len(finite_corr) else None,
                              "rank_units":"observation entropy; nested genuine draws"}
    return standardized,stability


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if not a.output.resolve().is_relative_to(HERE):
        raise ValueError("Output remains within probe race-3")
    widths=calibration(a.calibration)
    plan=json.loads((a.raw/PREPARED).read_text())
    data=read_results(a.raw,plan)
    fk=WristPositions()
    work=[]
    for key,(item,arrays,ledger,_) in data.items():
        for row in ledger["replies"]:
            q=row["observed_at"]
            current=arrays.get(f"q{q:04d}")
            if current is not None:
                work.append((key,q,fk(current),row["client_wall_ms"],row["computed_draws_ms"]))
    actual,correlation=repeat_test(work,widths,(3,6,8,12,16))
    write_json(a.output,{"schema":"tower-race3-ace-sample-stability/v1","calibration_camera_xyz_cell_width_m":widths.tolist(),
        "methods":"Each row uses a single fixed observation, measurements at K and nested draws; both arms scored in Cartesian coordinates",
        "source_sha256":{str(x/PREPARED):sha256_file(x/PREPARED) for x in (a.raw,a.calibration)},"partial_vs_full_rank":correlation,"cases":actual})
    print(correlation)


if __name__=="__main__":
    main()
