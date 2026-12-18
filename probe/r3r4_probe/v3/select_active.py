"""Freeze an interval detector from grouped development predictions, then report held-out performance."""

import argparse
from collections import defaultdict
from hashlib import sha256
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from interval import IntervalMetric
from active_data import layout_key
from prepare import write_json

TRACKS=("active","recoverable","after_b","terminal","pre_a")
BUDGETS=(.08,.10,.12,.14,.15)


def read_rows(path):
    with gzip.open(path,"rt") as f:
        return [json.loads(line) for line in f]


def pack(rows):
    scores=[np.stack([r["scores"][head] for head in TRACKS],axis=-1) for r in rows]
    T=max(map(len,scores))
    out=np.zeros((len(scores),T,len(TRACKS)),dtype=np.float32)
    for i,value in enumerate(scores):
        out[i,:len(value)]=value
    return out


def feature_score(logits,tag,formula):
    score=expit(4*(logits[:,:,0]-.5)) if "-ridge-" in tag else expit(logits[:,:,0])
    if formula=="active":
        return score
    if formula=="focus_local":
        local=expit(logits[:,:,1])
        return .90*score+.10*local
    if formula=="max_local":
        local=expit(logits[:,:,1])
        return np.maximum(score,.89*local)
    if formula=="stop_after_b":
        recent=expit(logits[:,:,2])
        return score-.10*recent
    if formula=="slope":
        prev=np.c_[score[:,:1],score[:,:-1]]
        return score+.12*np.maximum(score-prev,0)
    raise ValueError(formula)


def weighted(values,rule):
    return sum(mass*values[tag,formula] for tag,formula,mass in rule)


def metric_value(metric,score):
    return metric.development(score)["quality"]


def read_scores(run,kind,names):
    outputs={}
    keys=None
    for tag in names:
        rows=read_rows(run/f"{kind}-{tag}.jsonl.gz")
        current=[r["id"] for r in rows]
        if keys is not None and keys!=current:
            raise ValueError(f"Misaligned {kind} predictions")
        outputs[tag]=pack(rows)
        keys=current
    return rows,outputs


def transform_all(outputs):
    return {(tag,formula):feature_score(score,tag,formula) for tag,score in outputs.items()
            for formula in (("active","slope") if "-tree-" in tag or "-ridge-" in tag else
                            ("active","focus_local","max_local","stop_after_b","slope"))}


def order_search(run):
    freeze=json.loads((run/"frozen-search.json").read_text())
    oof,logits=read_scores(run,"oof",freeze["materialized"])
    bank=transform_all(logits)
    parts=[np.array([i for i,r in enumerate(oof) if r["fold"]==fold]) for fold in range(3)]
    fold_metric=[IntervalMetric([oof[i] for i in subset]) for subset in parts]
    maxT=next(iter(bank.values())).shape[1]
    def review(recipe):
        score=weighted(bank,recipe)
        return float(np.mean([metric_value(m,score[subset,:m.t]) for subset,m in zip(parts,fold_metric,strict=True)]))
    solitary=[(review([(tag,f,1.)]),[(tag,f,1.)]) for tag,f in bank]
    family={}
    for company in sorted(solitary,reverse=True):
        family.setdefault(company[1][0][0],company)
    elites=list(family.values())[:8]
    orders=solitary.copy()
    for left,right in itertools.combinations(elites,2):
        a,va,_=left[1][0]
        b,vb,_=right[1][0]
        for p in (.33,.5,.67):
            recipe=[(a,va,p),(b,vb,1.-p)]
            orders.append((review(recipe),recipe))
    for trio in itertools.combinations(elites[:5],3):
        recipe=[(x[1][0][0],x[1][0][1],1./3) for x in trio]
        orders.append((review(recipe),recipe))
    orders.sort(reverse=True)
    selected=orders[0][1]
    raw=weighted(bank,selected)
    ops=[]
    for budget in BUDGETS:
        predicted=[]
        for i,(subset,m) in enumerate(zip(parts,fold_metric,strict=True)):
            train_negs=np.concatenate([other.maxima(raw[idx,:other.t])[0] for j,(other,idx) in
                                        enumerate(zip(fold_metric,parts,strict=True)) if i!=j])
            t=m.cutoff(train_negs,budget,corr=True)
            result=m.summarize(raw[subset,:m.t],t)
            predicted.append(result)
        hit=sum(v["all"]["hits"] for v in predicted)/sum(v["all"]["events"] for v in predicted)
        success=sum(v["success"]["hits"] for v in predicted)/sum(v["success"]["events"] for v in predicted)
        false=sum(v["off_event"]["alarms"] for v in predicted)/sum(v["off_event"]["episodes"] for v in predicted)
        quality=(min(hit/.8,1.1)+min(success/.55,1.2))/2-3.*max(false-.135,0)
        ops.append({"nominal":budget,"internal_recall":hit,"internal_success_recall":success,"internal_off_event":false,
                    "validation_free_utility":quality})
    allowed=[x for x in ops if x["internal_off_event"]<=.142]
    operating=max(allowed or ops,key=lambda x:x["validation_free_utility"])
    print(f"Selected {selected} OOF={orders[0][0]:.4f}, calibration target {operating['nominal']:.0%}",flush=True)
    ret={"primary":selected,"threshold_choice":operating,"threshold_ablation":ops,
         "model_ablation":[{"quality":score,"recipe":recipe} for score,recipe in orders]}
    write_json(run/"frozen-interval.json",ret)
    return ret


def arrays_for(records,metric,cutoff):
    score=metric.padded(records)
    high=score>cutoff
    event=(high[metric.event_episode]&metric.events).any(axis=1)
    bins=defaultdict(lambda:np.zeros(6,dtype=int))
    for i,row in enumerate(metric.rows):
        observed=metric.clean[i].any()
        bins[layout_key(row)][4:]+= [int(observed),int((high[i]&metric.clean[i]).any())]
    for i,selected in enumerate(event):
        k=layout_key(metric.rows[metric.event_episode[i]])
        case=bool(metric.event_group[i,0])
        bins[k][:4]+=[1,int(selected),int(case),int(case and selected)]
    mat=np.stack(list(bins.values()))
    rng=np.random.default_rng(241202)
    part=mat[rng.integers(len(mat),size=(3000,len(mat)))].sum(axis=1)
    return {g:np.quantile(np.divide(part[:,n],part[:,d],out=np.zeros(len(part)),where=part[:,d]>0),[.025,.975]).tolist()
            for g,n,d in (("all_recall",1,0),("success_recall",3,2),("off_event_rate",5,4))}


def compare_v2(root,cal,rows,budget):
    release=json.loads((root/"release.json").read_text())
    tag=release["recipe_key"]
    pred={}
    for kind,sequence in (("cal",cal),("val",rows)):
        records={r["id"]:r for r in read_rows(root/"extension"/f"{kind}-blend-{tag}.jsonl.gz")}
        pred[kind]=[records[r["id"]]["scores"] for r in sequence]
    met,met_cal=IntervalMetric(rows),IntervalMetric(cal)
    active=met.padded([r["active"] for r in pred["val"]])
    c_active=met_cal.padded([r["active"] for r in pred["cal"]])
    t=met_cal.cutoff(met_cal.maxima(c_active)[0],budget,corr=True)
    out={"v2_active_recalibrated":met.summarize(active,t)}
    for key,profile in release["policies"].items():
        blend=[.55*np.asarray(r["a50"])+.45*np.maximum(r["a11_25"],r["a26_50"]) for r in pred["val"]]
        out[f"v2_{key}"]=met.summarize(blend,profile["cutoff"])
    return out


def final(args):
    chosen=order_search(args.run)
    recipe=chosen["primary"]
    tags=list(dict.fromkeys(x[0] for x in recipe))
    cal,cal_raw=read_scores(args.run,"cal",tags)
    cal_scores=weighted(transform_all(cal_raw),recipe)
    cmetr=IntervalMetric(cal)
    cut=cmetr.cutoff(cmetr.maxima(cal_scores)[0],chosen["threshold_choice"]["nominal"],corr=True)
    hashes={tag:sha256((args.run/f"{tag}.pt").read_bytes()).hexdigest() for tag in tags}
    # This write precedes reading the validation predictions.
    locked={"recipe":recipe,"model_sha256":hashes,"threshold":cut,"goal":{"all":.80,"success":.55,"off_event":.15},
            "calibration":cmetr.summarize(cal_scores,cut)}
    write_json(args.run/"interval-checkpoint.json",locked)
    val,val_raw=read_scores(args.run,"val",tags)
    vmetr=IntervalMetric(val)
    final_scores=weighted(transform_all(val_raw),recipe)
    results=vmetr.summarize(final_scores,cut,detail=True)
    records=results.pop("per_episode")
    report=locked|{"validation":results,"layout_bootstrap_ci95":arrays_for(final_scores,vmetr,cut),
                   "prior_controller_comparison":compare_v2(args.v2,cal,val,chosen["threshold_choice"]["nominal"])}
    write_json(args.run/"interval-results.json",report)
    with gzip.open(args.run/"interval-validation-scores.jsonl.gz","wt") as f:
        for row in records:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
    print(json.dumps({"goal":report["goal"],"results":{k:results[k] for k in ("all","success","confirmed","confirmed_success","off_event","passes_goal")},
                      "bootstrap":report["layout_bootstrap_ci95"]},indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--v2",type=Path,required=True)
    final(p.parse_args())
