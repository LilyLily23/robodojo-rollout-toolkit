"""Fit a compact within-chunk readout over cached causal query-probe heads."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from train_probe import TASKS, Windows, attach_chunks, attach_flows, chunk_features, open_base, stable_prob, write_json
from probe_select import FORMULAS, calibration_cutoff, counts, members, old_interval, read_segment, summary
from select_probe import quality
from slot_probe import OFFSETS, bounds, expand_rows, fallback_at_slots, pick_scores, route
from stream_probe import View


def features(heads, past, motion, phase, task):
    pre = np.concatenate((heads, heads-past), axis=-1)
    x = np.broadcast_to(pre[...,None,:], (*pre.shape[:-1],len(OFFSETS),pre.shape[-1]))
    phase = np.asarray(phase)[...,None,None]
    t = np.broadcast_to(phase, (*x.shape[:-1],1))
    task = np.broadcast_to(np.eye(len(TASKS),dtype=np.float32)[task][...,None,:],(*x.shape[:-1],len(TASKS)))
    slot = np.broadcast_to(np.eye(len(OFFSETS),dtype=np.float32),(*x.shape[:-1],len(OFFSETS)))
    age = np.arange(len(OFFSETS),dtype=np.float32) * .25
    motion = motion[...,::2,14:]
    return np.concatenate((x,t,task,slot, x[...,:heads.shape[-1]]*age[None,None,:,None],
                           np.clip(motion,-1.5,1.5)),axis=-1).astype(np.float32)


def input_rows(data, ids, heads):
    motion = data.pad(data.raw("chunk"))[ids]
    shape = heads[0].shape
    now = np.concatenate(heads,axis=-1)
    prior = np.concatenate((now[:,:1],now[:,:-1]),axis=1)
    phase = data.phase[ids,:,0].numpy()
    task = np.broadcast_to(data.task[ids,None].numpy(),shape[:2])
    a = features(now,prior,motion,phase,task)
    return a.reshape(len(ids),shape[1]*len(OFFSETS),-1)


def model_logits(x, coef, bias):
    return stable_prob(x @ coef + bias).astype(np.float32)


def fit(x, truth, weight, weak, cfg):
    base = weight[...,:2] + cfg * weak[...,None]
    outputs = []
    for k in range(2):
        y,w=truth[...,k],base[...,k]
        keep=w>0
        target=y[keep]
        w=w[keep].copy()
        balance=w[target==0].sum()/max(1.,w[target==1].sum())
        w*=np.where(target>0,min(20.,balance),1.)
        solver=LogisticRegression(C=.22,max_iter=95)
        solver.fit(x[keep], target, sample_weight=w)
        outputs.append(solver)
    return (np.column_stack([m.coef_[0] for m in outputs]).astype(np.float32),
            np.asarray([m.intercept_[0] for m in outputs],dtype=np.float32))


def read_features(data, pools, stage):
    rows, w, raw = read_segment(stage,pools)
    by_id={r["id"]:i for i,r in enumerate(data.rows[:data.n_recent])}
    ids=np.asarray([by_id[r["id"]] for r in rows])
    bank=[]
    for tag in pools:
        feed=np.zeros((len(rows),data.T,5),dtype=np.float32)
        for i,p in enumerate(raw[tag]): feed[i,:len(p)] = p
        bank.append(feed)
    return ids,w,input_rows(data,ids,bank)


def train(args):
    data=open_base(args)
    attach_chunks(data,args.cache)
    all_,v4=members(args.runs,args.v4)
    preferred=json.loads((args.query/"frozen-probe.json").read_text())["recipe"]
    tags=list(dict.fromkeys([r[0] for r in preferred]+[v4[0][0]]))
    sources={name:all_[name] for name in tags}
    dev,q,x=read_features(data,sources,"oof")
    truth,weights,dense=bounds(data)
    y,w=truth[dev].numpy(),weights[dev].numpy()
    weak=dense.weak_empty[dev]
    labels=np.asarray([r["fold"] for r in q.rows])
    windows=Windows(expand_rows(data.subset(dev)),data.T*len(OFFSETS))
    split=[Windows([r for i,r in enumerate(windows.rows) if labels[i]==k],windows.width) for k in range(3)]
    iv,cut=old_interval(args.v3,"oof",q)
    base=fallback_at_slots(iv,windows,q)
    choices=[]
    for weak_mass in (.13,.28):
        p=np.zeros((*windows.valid.shape,2),np.float32)
        for k in range(3):
            tr=labels!=k
            p[~tr]=model_logits(x[~tr],*fit(x[tr],y[tr],w[tr],weak[tr],weak_mass))
        for early in (.18,.43,.68):
            raw=p[...,0]*(1-early)+p[...,1]*early
            for mode in ("all","peak","two","first-close"):
                score=pick_scores(route(raw,mode),windows)
                null=windows.negative_max(score)
                for shift in (-.006,.006,.018):
                    state=base>cut+shift
                    forced=(state&windows.clean).any(1)
                    for budget in (.07,.076,.08):
                        total=np.zeros(10,dtype=int)
                        for k,segment in enumerate(split):
                            keep=labels!=k
                            t=calibration_cutoff(null[keep],forced[keep],budget)
                            total+=counts(segment,z_alarm(score[~keep],t)|state[~keep])
                        record=summary(total)
                        choices.append({"weak":weak_mass,"early":early,"routing":mode,"budget":budget,"iv_threshold":cut+shift,
                                        "development":record,"objective":quality(record)})
    feasible=[r for r in choices if r["development"]["passes"]["off"] and r["development"]["passes"]["active"]]
    best=max(feasible or choices,key=lambda c:c["objective"])
    coefs,bias=fit(x,y,w,weak,best["weak"])
    cal,old,cal_x=read_features(data,sources,"cal")
    view=Windows(expand_rows(data.subset(cal)),data.T*len(OFFSETS))
    p=model_logits(cal_x,coefs,bias)
    raw=p[...,0]*(1-best["early"])+p[...,1]*best["early"]
    signal=pick_scores(route(raw,best["routing"]),view)
    iv,_=old_interval(args.v3,"cal",old)
    active=fallback_at_slots(iv,view,old)>best["iv_threshold"]
    threshold=calibration_cutoff(view.negative_max(signal),(active&view.clean).any(1),best["budget"])
    args.out.mkdir(parents=True,exist_ok=False)
    for tag, folder in sources.items():
        file=folder/f"{tag}.pt"
        shutil.copyfile(file,args.out/file.name)
    np.savez(args.out/"pulse-coefficients.npz",coef=coefs,bias=bias)
    hashes={tag:sha256((args.out/f"{tag}.pt").read_bytes()).hexdigest() for tag in tags}
    card={**best,"threshold":threshold,"models":tags,"hashes":hashes,"slots":OFFSETS,
          "coefficient_sha256":sha256((args.out/"pulse-coefficients.npz").read_bytes()).hexdigest(),
          "calibration":summary(counts(view,z_alarm(signal,threshold)|active))}
    write_json(args.out/"pulse-frozen.json",card)
    print("Frozen pulse",card,flush=True)


def z_alarm(score, threshold):
    return score>np.float32(threshold)+1e-6


def evaluate(args):
    c=json.loads((args.out/"pulse-frozen.json").read_text())
    data=open_base(args)
    attach_chunks(data,args.cache)
    views=[]
    for tag in c["models"]:
        raw=(args.out/f"{tag}.pt").read_bytes()
        if sha256(raw).hexdigest()!=c["hashes"][tag]:raise ValueError("Underlying query probe changed")
        views.append(View(raw,tag,FORMULAS["near"]))
    attach_flows(data,set().union(*(v.keys for v in views)))
    ids=data.members["validation"]
    rows=data.subset(ids)
    old=Windows(rows,data.T)
    dense=Windows(expand_rows(rows),data.T*len(OFFSETS))
    with torch.inference_mode():
        heads=[stable_prob(v.batch_logits(data,ids)) for v in views]
    x=input_rows(data,ids,heads)
    file=args.out/"pulse-coefficients.npz"
    if sha256(file.read_bytes()).hexdigest()!=c["coefficient_sha256"]:raise ValueError("Pulse coefficients changed")
    with np.load(file,allow_pickle=False) as f:p=model_logits(x,f["coef"],f["bias"])
    value=p[...,0]*(1-c["early"])+p[...,1]*c["early"]
    score=pick_scores(route(value,c["routing"]),dense)
    iv,_=old_interval(args.v3,"val",old)
    active=fallback_at_slots(iv,dense,old)>c["iv_threshold"]
    flags=z_alarm(score,c["threshold"])|active
    metrics=summary(counts(dense,flags))
    by=dense.score(flags,detail=True)
    by.pop("details")
    by.pop("passes_goal")
    write_json(args.out/"pulse-validation.json",{"release":metrics,"by_group":by,"slots":int(dense.valid.sum()),"queries":int(old.valid.sum())})
    with gzip.open(args.out/"pulse-validation-queries.jsonl.gz","wt") as fout:
        for i,row in enumerate(dense.rows):
            n=len(row["clocks"])
            record={k:row[k] for k in ("id","task","clocks","query_frames","slots","source_queries","events")}
            fout.write(json.dumps({**record,"score":score[i,:n].tolist(),"alarm":flags[i,:n].tolist()})+"\n")
    print("Pulse result",metrics,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("train","evaluate"))
    for k in ("cache","layers","assignment","out","v3"):
        parser.add_argument(f"--{k}",type=Path,required=True)
    for k in ("query","v4","tokens"):
        parser.add_argument(f"--{k}",type=Path)
    parser.add_argument("--runs",type=Path,nargs="+")
    args=parser.parse_args()
    torch.set_num_threads(2)
    (train if args.action=="train" else evaluate)(args)
