#!/usr/bin/env python3
"""Fit positive-only novelty methods and evaluate real fixed-prior and sampled signals."""

import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
from scipy.linalg import cholesky, solve_triangular, svd
from scipy.stats import rankdata

from arx_kinematics import WristPositions, acc_score, calibrated_cell_widths, entropy_profile
from fit_shadow_probe import case_summary
from opportunities import BENCHMARK, HERE, REFERENCES, TRAIN, WHITE_LIST, allowlist, read_jsonl, registered_inputs, require, sha256_file, write_json
from run_diagnostics import PREPARED, RESULT
from diagnostic_policy import diagnostic_digest
from initial_features import FIXED_PRIOR_SHA256

sys.path.insert(0, str(BENCHMARK/"race2"))
from metrics import calibrate, score_case, validate


PAPER = {"fiper":"https://arxiv.org/html/2510.09459v1","vla-fail":"https://arxiv.org/html/2606.21386v2",
         "fiper_code":"https://github.com/learnsyslab/fiper/blob/main/evaluation/method_eval_classes/entropy_eval.py"}


def check_schedule(plan):
    cohorts={role:{(r["selector"],r["layout"]) for r in plan["items"] if r["role"]==role}
             for role in ("fit","calibration","test")}
    for name,group in cohorts.items():
        require(group and not group.difference(allowlist(WHITE_LIST)),f"Invalid {name} split")
        require(all(not group & keys for role,keys in cohorts.items() if role!=name),"Fit/calibration/test layouts overlap")
    return cohorts


def read_results(bundle, plan):
    observed={}
    expected={item["id"]:item for item in plan["items"]}
    for key, row in expected.items():
        base=bundle/key
        meta=base/RESULT
        if not meta.is_file():
            continue
        ledger=json.loads(meta.read_text())
        require(ledger["item"]==row,"Observation schedule changed")
        require(ledger["policy"]["fixed_noise_sha256"] == FIXED_PRIOR_SHA256,
                "LLMD requires the frozen prior at every observation and split")
        file=base/"diagnostic-arrays.npz"
        require(sha256_file(file)==ledger["arrays_sha256"],"Diagnostic tensors changed")
        with np.load(file,allow_pickle=False) as data:
            out={name:data[name] for name in data.files}
        require(out["query_step"].tolist()==[q["q"] for q in row["queries"]] and len(out["tokens"])==len(ledger["replies"]),
                "Token evidence doesn't cover its actual observations")
        for q,reply,token,features in zip(row["queries"],ledger["replies"],out["tokens"],out["observation"],strict=True):
            samples=out.get(f"q{q['q']:04d}",np.empty((0,50,14),dtype=np.float32))
            require(reply["noise_sha256"]==FIXED_PRIOR_SHA256 and reply["execution"] is False and
                    len(samples)==len(set(reply["action_draw_noise_sha256"]))==q["draws"] and
                    q["sha256"]==reply["source_observation_sha256"] and q["q"]==reply["observed_at"] and
                    reply["rpc_payload_sha256"]==diagnostic_digest(reply["query"],token,features,samples),
                    "Diagnostic receipt does not match its observation, tokens and action samples")
        accepted=Path(row["source_episode"])/"acceptance.json"
        require(sha256_file(accepted)==row["acceptance_sha256"],"Source acceptance changed")
        if row["role"] in ("fit","calibration"):
            require(json.loads(accepted.read_text())["verdict"] == "pass", "Positive-only method consumed a failure rollout")
        observed[key] = (row,out,ledger,{"receipt":sha256_file(meta),"arrays":ledger["arrays_sha256"]})
    return observed


def diagnostic_latency(items):
    groups = {}
    for _, _, ledger, _ in items.values():
        backend = ledger["policy"]["stock"]["backend"]
        for row in ledger["replies"]:
            k = len(row["action_draw_noise_sha256"])
            groups.setdefault(f"{backend}/K={k}", []).append(row)
    summary = {}
    for key, rows in groups.items():
        rows.sort(key=lambda r:r["started_utc"])
        fields = ("client_wall_ms", "computed_tokens_ms", "computed_draws_ms", "first_draw_ms")
        metrics = {}
        for field in fields:
            values = [row[field] for row in rows if row.get(field) is not None]
            if values:
                metrics[field] = {"p50_p95_max": np.percentile(values, [50,95,100]).tolist(),
                                  "first_recorded_ms": values[0]}
        summary[key] = {"requests":len(rows), "latencies_ms": metrics}
    return summary


def observation_matrices(items):
    group=[]
    for row, data, _, _ in items:
        group.append(data["observation"])
    return np.concatenate(group)


def spawn_projection(size,width,seed):
    rng=np.random.default_rng(seed)
    return rng.normal(size=(size,width)).astype(np.float32)/math.sqrt(size)


def llmd_train(fitting, dim=96):
    all_tokens=np.concatenate([data["tokens"] for _,data,_,_ in fitting]).astype(np.float32)
    projection=spawn_projection(all_tokens.shape[2],dim,17003)
    projected=all_tokens @ projection
    center=projected.mean(axis=0,dtype=np.float64)
    centered=projected-center
    covariance=np.einsum("nth,ntj->thj",centered,centered,optimize=True)/len(centered)
    # The tower has far fewer unique successful observations than the original finetuning corpus.
    # Shrink each separate token covariance while retaining cross-channel directions.
    diagonal=np.diag_indices(dim)
    shrink=.12
    scale=np.trace(covariance,axis1=1,axis2=2)/dim
    covariance*=1-shrink
    covariance[:, diagonal[0], diagonal[1]]+=(shrink*scale+1e-6)[:,None]
    transform=np.stack([solve_triangular(cholesky(c,lower=True), np.eye(dim),lower=True) for c in covariance])
    return {"projection":projection,"center":center,"whitening":transform}


def llmd_score(fit,tokens):
    started=perf_counter_ns()
    x=tokens @ fit["projection"] - fit["center"]
    z=np.einsum("nsi,sji->nsj",x,fit["whitening"],optimize=True)
    val=np.square(z).sum(axis=-1)
    ms=(perf_counter_ns()-started)/1e6/max(1,len(tokens))
    return val,np.max(val,axis=1),ms


def llmd_full_train(fitting, pooled=False):
    tokens = np.concatenate([data["tokens"] for _, data, _, _ in fitting]).astype(np.float64)
    if pooled:
        tokens = tokens.mean(axis=1, keepdims=True)
    center = tokens.mean(axis=0)
    basis, variance = [], []
    for values in (tokens-center).swapaxes(0, 1):
        _, singular, directions = svd(values, full_matrices=False, check_finite=False)
        basis.append(directions)
        variance.append(singular**2 / len(tokens))
    return {"center": center, "basis": np.stack(basis), "variance": np.stack(variance)}


def llmd_full_score(fit, tokens):
    started = perf_counter_ns()
    delta = tokens-fit["center"]
    # The covariance on the remaining orthogonal directions is zero before the paper's ridge term.
    token_major = delta.swapaxes(0, 1)
    basis = fit["basis"]
    component = token_major @ basis.swapaxes(-1, -2)
    residual = token_major - component @ basis
    ridge = 1e-6
    val = (np.square(component)/(fit["variance"][:, None, :]+ridge)).sum(axis=-1)
    val += np.square(residual).sum(axis=-1)/ridge
    val = val.T
    ms = (perf_counter_ns()-started)/1e6/max(1,len(tokens))
    return val, np.max(val, axis=1), ms


def rnd_networks(width):
    import torch

    target=torch.nn.Sequential(torch.nn.Linear(width,128),torch.nn.GELU(),torch.nn.Linear(128,64),torch.nn.GELU(),
                               torch.nn.Linear(64,32))
    pred=torch.nn.Sequential(torch.nn.Linear(width,192),torch.nn.GELU(),torch.nn.Linear(192,128),torch.nn.GELU(),
                             torch.nn.Linear(128,64),torch.nn.GELU(),torch.nn.Linear(64,32))
    return target,pred


def rnd_train(fitting):
    import torch

    torch.set_num_threads(3)
    torch.manual_seed(17003)
    torch.use_deterministic_algorithms(True)
    raw=observation_matrices(fitting)
    mean=raw.mean(axis=0)
    scale=np.maximum(raw.std(axis=0), .008)
    data=torch.as_tensor(np.clip((raw-mean)/scale,-10,10))
    target,pred=rnd_networks(data.shape[-1])
    with torch.no_grad():
        required=target(data)
    optimizer=torch.optim.AdamW(pred.parameters(),lr=.002,weight_decay=.0001)
    rng=np.random.default_rng(17003)
    history=[]
    for _ in range(250):
        order=rng.permutation(len(data))
        for index in np.array_split(order,max(1,len(order)//48)):
            loss=(pred(data[index])-required[index]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        history.append(float(loss.detach()))
    return (target,pred,mean,scale,history)


def rnd_score(fit, observation):
    import torch

    target,pred,mean,scale,_=fit
    with torch.no_grad():
        x=torch.as_tensor(np.clip((observation-mean)/scale,-10,10))
        return torch.linalg.vector_norm(target(x)-pred(x),dim=1).numpy()


def maximal_cutoff(episodes, alpha, budget=None):
    # One max score per calibration layout. Each archived calibration layout has one successful rollout.
    windows=[[y for q,y in rows if budget is None or q<=budget] for rows in episodes]
    maxima=sorted(max(y) for y in windows if y)
    n=len(maxima)
    index=int(np.ceil((n+1)*(1-alpha)))
    return {"cutoff":float(maxima[index-1]) if 1<=index<=n else None,"calibration_layouts":n,"alpha":alpha,
            "finite_sample_rank_in_ascending_order":index}


def auc(labels, scores):
    y=np.asanyarray(labels, dtype=bool)
    if not y.any() or y.all():
        return None
    ranked=rankdata(scores,method="average")
    pos=int(y.sum())
    return float((ranked[y].sum()-pos*(pos+1)/2)/(pos*(len(y)-pos)))


def prefix_evaluate(data, references, cutoffs, common_budget):
    scored=[]
    for key,points in data.items():
        records=[p for p in points if p[0]<=common_budget]
        if not records or references[key]["steps"] < common_budget:
            continue
        risk=max(p[1] for p in records)
        measured=float(cutoffs["cutoff"]) if cutoffs["cutoff"] is not None else np.inf
        first=min((q for q,s in records if s>measured),default=None)
        ref=references[key]
        scored.append((key,ref["terminal_failure"],risk,first))
    group={"failures":sum(p[1] for p in scored),"passes":sum(not p[1] for p in scored)}
    return {"layout_count":len({(references[k]["selector"],references[k]["layout"]) for k,*_ in scored}),
            "auc":auc([row[1] for row in scored],[row[2] for row in scored]),
            "alerted_failures":{"num":sum(row[1] and row[3] is not None for row in scored),"den":group["failures"]},
            "alerted_passes":{"num":sum(not row[1] and row[3] is not None for row in scored),"den":group["passes"]},
            "earliest_alerts":{k:v for k,_,_,v in scored}}


def stat_scores(observed, opts):
    grouped={role:[item for item in observed.values() if item[0]["role"]==role] for role in ("fit","calibration","test")}
    require(len(grouped["fit"])>=12 and len(grouped["calibration"])>=9, "Need sufficient successful held-layout anchors")
    f=llmd_full_train(grouped["fit"])
    pooled=llmd_full_train(grouped["fit"],pooled=True)
    reduced=llmd_train(grouped["fit"])
    r=rnd_train(grouped["fit"])
    cards={f"llmd_{key}":arr for key,arr in f.items()}
    cards.update({f"llmd_projected_{key}":arr for key,arr in reduced.items()})
    cards.update({f"fixed_prior_pooled_{key}":arr for key,arr in pooled.items()})
    cards["rnd_input_mean"],cards["rnd_input_scale"]=r[2:4]
    for name,net in (("rnd_random_target",r[0]),("rnd_predictor",r[1])):
        cards.update({f"{name}_{k.replace('.','_')}":v.detach().numpy() for k,v in net.state_dict().items()})
    card=opts.output.parent/(opts.output.stem+"-models.npz")
    with card.open("xb") as out:
        np.savez_compressed(out,**cards)
    scores={"llmd":{},"fixed_prior_pooled":{},"llmd_projected":{},"rnd_oe":{}}
    token_data={}
    for key,(row, measured, ledger, _) in observed.items():
        if row["role"]=="fit":
            continue
        q=measured["query_step"].tolist()
        vals,llmd,compute=llmd_full_score(f, measured["tokens"])
        scores["llmd"][key]=list(zip(q,llmd.tolist(),strict=True))
        _,pool_scores,_=llmd_full_score(pooled, measured["tokens"].mean(axis=1, dtype=np.float64, keepdims=True))
        scores["fixed_prior_pooled"][key]=list(zip(q,pool_scores.tolist(),strict=True))
        _,projection,projected_compute=llmd_score(reduced, measured["tokens"])
        scores["llmd_projected"][key]=list(zip(q,projection.tolist(),strict=True))
        novelty=rnd_score(r,measured["observation"])
        scores["rnd_oe"][key]=list(zip(q,novelty.tolist(),strict=True))
        token_data[key]={"token_with_largest_distance":vals.argmax(axis=1).tolist(),"score_ms_per_q":compute,
                         "projected_score_ms_per_q":projected_compute,
                         "score_rpc_warm_p50_ms":float(np.median([row['client_wall_ms'] for row in ledger['replies']]))}
    return scores, {"llmd_ridge":1e-6,"llmd_full_width":f["center"].shape[1],"llmd_fit_observations":f["basis"].shape[1],
                    "llmd_ablation_projection_width":96,"llmd_ablation_covariance_diagonal_shrink":.12,"token_summary":token_data,
                    "rnd_last_epoch_mse":r[-1][-1],"model_card":str(card),"model_sha256":sha256_file(card)}


def ace_scores(data):
    fk=WristPositions()
    baseline=[]
    per_case={}
    for key,(row,arrays,ledger,_) in data.items():
        per={}
        for reply in ledger["replies"]:
            q=reply["observed_at"]
            name=f"q{q:04d}"
            if name not in arrays:
                continue
            per[q]=(fk(arrays[name]),reply["client_wall_ms"],reply["computed_draws_ms"])
            if row["role"]=="calibration":
                baseline.append(per[q][0].reshape(-1,2,3))
        if per:
            per_case[key]=per
    if not baseline:
        return {},{}
    widths=calibrated_cell_widths(np.concatenate(baseline))
    scores={}
    profile={}
    for key,values in per_case.items():
        scores[key]=[]
        for q,(arr,client,service) in values.items():
            h=entropy_profile(arr,widths)
            scores[key].append((q,float(h.mean())))
            profile[f"{key}/{q}"]={"draws":len(arr),"rpc_ms":client,"samples_compute_ms":service,
                                   "joint_entropy_bits_by_slot_and_arm":h.tolist()}
    return scores,{"calibration_xyz_cell_width_m":widths.tolist(),"cartesian_cell_width_factor":.01,"kinematics_urdf_sha256":sha256_file(fk.urdf),
                   "q_overlays":profile}


def diagnostics_acc(observed):
    fk=WristPositions()
    trajectories={}
    for key,(item,arrays,ledger,_) in observed.items():
        planned=[]
        for row in ledger["replies"]:
            step=row["observed_at"]
            data=arrays.get(f"q{step:04d}")
            if data is not None:
                planned.append((step,fk(data[0])))
        points=[]
        ema=None
        for (previous, old),(current,new) in zip(planned,planned[1:]):
            result=acc_score(old,new,current-previous)
            if result is None:
                ema=None
                continue
            ema=result if ema is None else .9*ema+.1*result
            points.append((current,ema))
        if points:
            trajectories[key]=points
    return trajectories


def combine_vla_fail(llmd, acc, ace, observed):
    cal=[key for key in acc if observed[key][0]["role"]=="calibration"]
    od=maximal_cutoff((llmd[key] for key in cal),.10)["cutoff"]
    ac=maximal_cutoff((acc[key] for key in cal),.10)["cutoff"]
    if od is None or ac is None or min(od,ac)<=0:
        return None,None
    output={}
    for key,points in ace.items():
        lmd=dict(llmd[key])
        active=dict(acc.get(key,[]))
        output[key]=[(q,max(lmd[q]/od,active.get(q,0)/ac)) for q,_ in points]
    return output,{"combined_cutoff":1.0,"llmd_max_cutoff":od,"acc_max_cutoff":ac,"calibration_layouts":len(cal),
                   "query_clock":"same real action sample slots; LLMD also available when overlap is empty"}


def causal_sum(scores, width):
    return {key:[(q,sum(value for _,value in seq[max(0,i-width+1):i+1])) for i,(q,_) in enumerate(seq)]
            for key,seq in scores.items()}


def combine_fiper(raw_rnd, ace, observed):
    # FIPER's simultaneous-threshold rule is min of two positive, independently calibrated score ratios.
    matched={}
    for key,points in ace.items():
        current=dict(raw_rnd[key])
        matched[key]=[(q,current[q]) for q,_ in points]
    rnd=causal_sum(matched,2)
    action=causal_sum(ace,2)
    cal=[key for key in action if observed[key][0]["role"]=="calibration"]
    oh=maximal_cutoff((rnd[key] for key in cal),.10)["cutoff"]
    ah=maximal_cutoff((action[key] for key in cal),.10)["cutoff"]
    if oh is None or ah is None or min(oh,ah)<=0:
        return None,None
    result={}
    for key,points in action.items():
        o=dict(rnd[key])
        result[key]=[(q,min(o[q]/oh,value/ah)) for q,value in points]
    return {"fiper_rnd_oe_window":rnd,"fiper_ace_window":action,"rnd-ace-and":result}, {
        "combined_cutoff":1.0,"rnd_oe_max_cutoff":oh,"ace_max_cutoff":ah,"two_score_AND":True,
        "calibration_layouts":len(cal),"causal_sum_width_on_shared_query_clock":2}


def central_channels(points, refs, delays=None):
    selected={"id":{},"rows":{}}
    for key,l in points.items():
        if key not in refs:
            continue
        steps=refs[key]["steps"]
        a=[[int(q),q+(delays.get((key,q),0)/40 if delays else 0),float(v)] for q,v in l if q<steps]
        a.sort(key=lambda v:(v[1],v[0]))
        selected["rows"][key]={"id":key,"threat_points":a,"loss_points":a.copy()}
        selected["id"][key]=refs[key]
    validate(selected["id"],selected["rows"])
    return selected


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    require(a.output.resolve().is_relative_to(HERE),"Keep evidence in race-3")
    plan=json.loads((a.bundle/PREPARED).read_text())
    cohorts=check_schedule(plan)
    observed=read_results(a.bundle,plan)
    scores,controls=stat_scores(observed,a)
    ace,ace_info=ace_scores(observed)
    combined=None
    if ace:
        scores["ace"]=ace
        scores["llmd_action_clock"]={}
        for key,seq in ace.items():
            current = dict(scores["llmd"][key])
            scores["llmd_action_clock"][key]=[(q,current[q]) for q,_ in seq]
        combined, fusion = combine_fiper(scores["rnd_oe"], ace, observed)
        if combined:
            scores.update(combined)
            ace_info["fusion"]=fusion
    acc=diagnostics_acc(observed)
    vla_fusion=None
    if acc:
        scores["acc"]=acc
        vla,vla_fusion=combine_vla_fail(scores["llmd"],acc,ace,observed)
        if vla:
            scores["llmd-acc-or"]=vla
    joint_names=("rnd-ace-and","llmd-acc-or")
    rows=registered_inputs(TRAIN,allowlist(WHITE_LIST))
    refs={key:r for key,r in read_jsonl(REFERENCES).items() if key in rows and rows[key]["signals"]["policy_hidden"]}
    separate={}
    for name, data in scores.items():
        cal={key:vals for key,vals in data.items() if observed[key][0]["role"]=="calibration"}
        tests={key:vals for key,vals in data.items() if key in refs and observed[key][0]["role"]=="test"}
        timestamps={q for seq in cal.values() for q,_ in seq}
        matched={key:[p for p in seq if p[0] in timestamps] for key,seq in tests.items()}
        thresholds=maximal_cutoff(cal.values(),.10) if name not in joint_names else {"cutoff":1.0,"family":"calibrated individual bands"}
        outcome={}
        for step in (250,450,500,550,600,650):
            usable=[v for k,v in cal.items() if observed[k][0]["steps"]>=step]
            selected = maximal_cutoff(usable,.10,budget=step) if name not in joint_names else thresholds
            outcome[str(step)]=prefix_evaluate(matched,refs,selected,step) | {"horizon_matched_cutoff": selected}
        all_refs={key:refs[key] for key in tests}
        simulations={}
        if thresholds["cutoff"] is not None and all_refs:
            c={ch:{"threshold":thresholds["cutoff"]} for ch in ("threat","loss")}
            per={(key,q["observed_at"]):q["client_wall_ms"] for key in tests for q in observed[key][2]["replies"]}
            for clock, by_id in (("matched_calibration_clock",matched),("all_observed_points",tests)):
                for mode in ("paused_control_steps","unpaused_with_measured_rpc"):
                    score_grid=central_channels(by_id,all_refs,per if mode.startswith("unpaused") else None)["rows"]
                    points={key:score_case(ref,score_grid[key],c) for key,ref in all_refs.items()}
                    simulations[f"{clock}/{mode}"]={"threshold_source":"independent successful layout maxima",
                        "summary":case_summary(all_refs,points),"cases":points}
        separate[name]={"calibration":thresholds,"prefix_metrics":outcome,"support_proxy_timing":simulations,"raw_per_episode":data}
        print(name,len(data),thresholds,"q500",outcome["500"]["auc"],flush=True)
    write_json(a.output,{"schema":"tower-race3-diagnostic-failure-baselines/v1","paper_links":PAPER,"suite":plan['suite'],
        "protocol":"successful rollout features instead of VLA finetuning demonstrations; matched disjoint layouts; restricted observation-clock diagnostics",
        "fit_cal_test_layouts":{name:sorted(layouts) for name,layouts in cohorts.items()},"completed":len(observed),
        "planned":len(plan["items"]),"outputs":separate,"model_meta":controls,"ace_meta":ace_info,"vla_fail_fusion":vla_fusion,
        "rpc_latency_by_sample_count":diagnostic_latency(observed),
        "replication_limits":{"llmd":"the full-width paper statistic with fixed prior and ridge is fit to successful archived tower observations instead of the original policy finetuning demonstrations",
            "llmd_projected":"an ablation for the small tower reference cohort using 96 dimensional projection and covariance shrinkage",
            "fixed_prior_pooled":"mean of the same 50 initial tokens before full-width ridge Mahalanobis scoring",
            "rnd_oe":"first VLM prefix masked pool and locally trained predictor for a fixed randomized network",
            "ace":"real repeated action draws at a restricted observation schedule and Cartesian forward kinematics; per-arm score averaged",
            "fiper":"two-call sums and constant conformal bands, an alternative defined in the paper; both signals must cross",
            "vla_fail":"constant per-signal band; either feature distance or action inconsistency can trigger. Recorded full K-draw transport time is reported in the joint timing tables", 
            "acc":"first repeated draw per observed time as a single-sample real overlapping plan; recorded controls are unaffected in the archive diagnostic"},
        "constituent_hashes":{key:v[3] for key,v in observed.items()},"prepare_sha256":sha256_file(a.bundle/PREPARED)})


if __name__=="__main__":
    main()
