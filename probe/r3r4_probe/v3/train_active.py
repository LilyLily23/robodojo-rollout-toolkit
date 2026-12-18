"""Train dedicated state probes on A/B intervals with causal sequence encoders."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import gzip
import json
from math import ceil
from pathlib import Path
import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingClassifier
import torch
from torch import nn
from torch.nn import functional as F

from active_data import ActiveData, TASKS
from active_model import ActiveNet, Config, HEADS
from interval import IntervalMetric
from cache_layers import VLM_INDICES, AE_INDICES
from prepare import write_json

SEEDS=(43,181,661)


def inputs_tabular(x,data,ids):
    seq=x[ids].numpy()
    prev=np.concatenate((seq[:,:1],seq[:,:-1]),axis=1)
    q=np.arange(1,seq.shape[1]+1,dtype=np.float32)[None,:,None]
    features=np.concatenate((seq,seq-prev,seq-seq[:,:1],seq-(seq.cumsum(axis=1)/q),data.phase[ids].numpy(),
                             np.broadcast_to(np.eye(len(TASKS),dtype=np.float32)[data.task[ids].numpy()][:,None],
                                             (*seq.shape[:2],len(TASKS)))),axis=2)
    return features


def assessments(logits,metric):
    return metric.development(logits[:,:,0])


@torch.inference_mode()
def predict(model,x,data,ids):
    model.eval()
    forecasts=[]
    for group in np.array_split(ids,ceil(len(ids)/96)):
        forecasts.append(model(x[group],data.phase[group],data.task[group]).numpy())
    return np.concatenate(forecasts)


def loss_targets(data,cfg,ids):
    y,w,events,clean,recoverable,confidence,weak=data.targets
    y,w=y[ids],w[ids].clone()
    events,clean,recoverable,confidence,weak=[v[ids] for v in (events,clean,recoverable,confidence,weak)]
    if cfg.weak:
        for h in (0,1,2,4):
            w[:,:,h]+=weak*cfg.weak
    positives=(y[:,:,0]>0)
    local=(y[:,:,1]>0)
    w[:,:,0]*=1+(cfg.case-1)*local
    # Preserve the same total influence for short and long labeled events.
    norm=events.sum(dim=2).clamp_min(1).float().pow(-.35)
    factor=(events*norm.unsqueeze(-1)).sum(dim=1)
    w[:,:,0]*=torch.where(positives,factor.clamp_min(.01),1.)
    episode_importance=torch.where(torch.tensor(data.is_legacy[ids]),cfg.legacy,1.)
    w*=episode_importance[:,None,None]
    confidence=confidence*episode_importance
    return y,w,events,clean,recoverable,confidence


def tab_fit(data,x,ids,targets,cfg):
    y,w,*_=targets
    fv=inputs_tabular(x,data,ids)
    labels=y[:,:,0].numpy()
    weight=w[:,:,0].numpy()
    keep=weight>0
    weight=weight[keep]
    weight*=np.where(labels[keep]>0,min(7.,max(1.,float(weight[labels[keep]==0].sum()/max(weight[labels[keep]>0].sum(),1e-6)))),1.)
    if cfg.arch=="ridge":
        model=Ridge(alpha=cfg.width,solver="cholesky").fit(fv[keep],labels[keep],sample_weight=weight)
    else:
        model=HistGradientBoostingClassifier(max_iter=cfg.width,max_leaf_nodes=15,learning_rate=.075,
                                             min_samples_leaf=22,l2_regularization=3.,random_state=43)
        model.fit(fv[keep],labels[keep],sample_weight=weight)
    return model


def tab_predict(model,x,data,ids):
    fv=inputs_tabular(x,data,ids)
    score=model.decision_function(fv.reshape(-1,fv.shape[-1])) if hasattr(model,"decision_function") else model.predict(fv.reshape(-1,fv.shape[-1]))
    out=np.zeros((*fv.shape[:2],len(HEADS)),dtype=np.float32)
    out[:,:,0]=score.reshape(fv.shape[:2])
    return out


def fit(data,cfg,fit_ids,dev_ids,partition,seed,epochs):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    x,specs=data.input(cfg.bank,fit_ids,partition)
    if cfg.legacy:
        if cfg.bank!="history":
            raise ValueError("Legacy training only supports action history")
        allowed={tuple(data.rows[i][k] for k in ("task","selector","layout")) for i in fit_ids}
        fit_ids=np.r_[fit_ids,[i for i in data.legacy if tuple(data.rows[i][k] for k in ("task","selector","layout")) in allowed]]
    target=loss_targets(data,cfg,fit_ids)
    if cfg.arch in {"ridge","tree"}:
        model=tab_fit(data,x,fit_ids,target,cfg)
        if dev_ids is None:
            return model,specs,None,[]
        logits=tab_predict(model,x,data,dev_ids)
        return model,specs,logits,[{"epoch":1,**assessments(logits,IntervalMetric(data.subset(dev_ids)))}]
    model=ActiveNet(cfg,x.shape[-1])
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.025)
    y,w,events,clean,local,confidence=target
    p=(w*y).sum((0,1))
    n=(w*(1-y)).sum((0,1))
    cls=(n/p.clamp_min(1)).clamp(1,10)
    loss=nn.BCEWithLogitsLoss(reduction="none",pos_weight=cls)
    scale=((n+cls*p)/len(y)).clamp_min(1e-4)
    heads=torch.tensor([1.,cfg.extra,.35*cfg.extra,.15*cfg.extra,.25*cfg.extra])
    dev=IntervalMetric(data.subset(dev_ids)) if dev_ids is not None else None
    best_score=-np.inf
    best=None
    logits_best=None
    recorded=[]
    for epoch in range(1,epochs+1):
        model.train()
        for batch in np.array_split(rng.permutation(len(fit_ids)),ceil(len(fit_ids)/56)):
            index=fit_ids[batch]
            logits=model(x[index],data.phase[index],data.task[index])
            base=(loss(logits,y[batch])*w[batch]).sum((0,1))/len(batch)
            objective=(base/scale*heads).sum()
            if cfg.bag or cfg.rank:
                s=logits[:,:,0]
                segment=events[batch]
                positive=s[:,None,:].masked_fill(~segment,-25.).amax(dim=2)
                negative=s.masked_fill(~clean[batch],-25.).amax(dim=1)
                weight=segment.any(dim=2)*confidence[batch,None]*(1+(cfg.case-1)*local[batch])
                normalizer=weight.sum().clamp_min(1.)
                event=(F.softplus(-positive)*weight).sum()/normalizer
                neg=(F.softplus(negative)*confidence[batch]).sum()/confidence[batch].sum().clamp_min(1.)
                objective+=cfg.bag*(event+.85*neg)
                objective+=cfg.rank*(F.softplus(.8+negative[:,None]-positive)*weight).sum()/normalizer
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(),4.)
            optimizer.step()
        if dev is not None:
            logits=predict(model,x,data,dev_ids)
            scored=assessments(logits,dev)
            recorded.append({"epoch":epoch,**scored})
            if scored["quality"]>best_score:
                best_score=scored["quality"]
                best={k:t.detach().clone() for k,t in model.state_dict().items()}
                logits_best=logits
    if best is not None:
        model.load_state_dict(best)
    return model,specs,logits_best,recorded


def save_scores(path,rows,logits):
    with gzip.open(path,"wt") as f:
        for row,score in zip(rows,logits,strict=True):
            write={k:row[k] for k in ("id","fold","clocks","events","steps","status","success","task","round","selector","layout")}
            write["scores"]={name:score[:len(row["clocks"]),i].tolist() for i,name in enumerate(HEADS)}
            f.write(json.dumps(write,ensure_ascii=False,allow_nan=False)+"\n")


def race(args):
    torch.set_num_threads(args.threads)
    data=ActiveData(args.cache,args.layers,args.assignment)
    args.out.mkdir(parents=True,exist_ok=True)
    initial=[
        Config("ae_base",arch="gru",bag=0,rank=0,case=1),
        Config("ae_tokens",arch="gru"),
        Config("ae_layers",arch="gru"),
        Config("vlm_mid",arch="lstm"),
        Config("vlm_layers",arch="lstm"),
        Config("vlm_pca",arch="gru"),
        Config("mixed",arch="gru"),
        Config("mixed_pca",arch="gru"),
        Config("early_visual",arch="gru"),
        Config("late_visual",arch="gru"),
        Config("mixed",arch="tcn"),
        Config("late_visual",arch="mlp"),
        Config("vlm_mid",arch="mlp"),
        Config("motion",arch="tree",width=105),
        Config("motion",arch="ridge",width=120),
        Config("history",arch="gru"),
        Config("history",arch="gru",legacy=.25),
        Config("vlm_layers",arch="gru",case=6.),
        Config("mixed",arch="gru",case=6.,bag=1.2,weak=.2),
        Config("mixed",arch="gru",bag=0.,rank=0.,case=4.),
    ]
    leaderboard={}
    configs={}
    oof={}
    started=time.monotonic()
    def run(cfg,fold,epochs):
        if time.monotonic()-started>args.search_seconds:
            raise TimeoutError("Training stage reached its stated time budget")
        fit_ids,dev_ids=data.folds(fold)
        cfg_name=cfg.tag
        configs[cfg_name]=cfg
        _,_,score,history=fit(data,cfg,fit_ids,dev_ids,f"fold{fold}",SEEDS[0],epochs)
        best=max(history,key=lambda r:r["quality"])
        leaderboard.setdefault(cfg_name,{})[str(fold)]={"best":best,"epochs":history}
        oof[cfg_name,fold]=score
        print(f"{cfg_name} f{fold} quality={best['quality']:.4f}, 14%/all={best['at14_all']:.3f} 14%/success={best['at14_success']:.3f}",flush=True)
        write_json(args.out/"search.json",leaderboard)
    if args.screen_layers:
        for key in [f"v{i}" for i in range(19)]+[f"a{i}" for i in range(19)]:
            run(Config(key,arch="ridge",width=120,case=3),0,1)
        ordered=sorted(leaderboard,key=lambda n:leaderboard[n]["0"]["best"]["quality"],reverse=True)
        single=[configs[n].bank for v in ("v","a") for n in [n for n in ordered if n.startswith(v)][:3]]
        single_names=[Config(bank,arch="gru",width=48) for bank in single]
        initial+=single_names
    for cfg in initial:
        run(cfg,0,args.epochs)
    avg=lambda name:np.mean([x["best"]["quality"] for x in leaderboard[name].values()])
    names=sorted([c.tag for c in initial],key=avg,reverse=True)
    finalists=set(names[:8])
    for pref in ("ae","vlm","motion","history","mixed"):
        finalists.add(next(n for n in names if n.startswith(pref)))
    for name in sorted(finalists):
        for fold in (1,2):
            run(configs[name],fold,args.epochs)
    refinement=[]
    for name in sorted(finalists,key=avg,reverse=True)[:3]:
        cfg=configs[name]
        if cfg.arch not in {"tree","ridge"}:
            refinement.extend([replace(cfg,drop=.28,lr=.0009,case=5.),replace(cfg,width=96,bag=.9,rank=.6),
                               replace(cfg,bag=.25,rank=0.,weak=.25,case=7.)])
    for cfg in refinement:
        if cfg.tag in finalists:
            continue
        for fold in range(3):
            run(cfg,fold,args.refine_epochs)
        finalists.add(cfg.tag)
    ordered=sorted(finalists,key=avg,reverse=True)
    materialized=list(dict.fromkeys(ordered[:args.keep]+[next(n for n in ordered if n.startswith(p)) for p in ("vlm","ae","motion","history","mixed")]))
    fit_ids=data.members["fit"]
    write_json(args.out/"frozen-search.json",{"selected":ordered[0],"ranked":[[n,float(avg(n))] for n in ordered],"materialized":materialized})
    for name in materialized:
        cfg=configs[name]
        epoch=max(3,int(np.median([v["best"]["epoch"] for v in leaderboard[name].values()])))
        fit_notes={}
        rows=[]
        values=[]
        for fold in range(3):
            rows.extend(data.subset(data.folds(fold)[1]))
            values.extend(oof[name,fold])
        save_scores(args.out/f"oof-{name}.jsonl.gz",rows,np.asarray(values))
        models=[]
        cal=[]
        val=[]
        for seed in (SEEDS[:args.seeds] if cfg.arch not in {"ridge","tree"} else SEEDS[:1]):
            model,specs,_,_=fit(data,cfg,fit_ids,None,"full",seed,epoch)
            x,_=data.input(cfg.bank,fit_ids,"full")
            func=tab_predict if cfg.arch in {"tree","ridge"} else predict
            cal.append(func(model,x,data,data.members["calibration"]))
            val.append(func(model,x,data,data.members["validation"]))
            models.append(model if cfg.arch in {"tree","ridge"} else model.state_dict())
        payload={"cfg":asdict(cfg),"features":[{k:torch.from_numpy(v) if isinstance(v,np.ndarray) else v for k,v in d.items()}
                                              for d in specs],"members":models,"heads":HEADS}
        torch.save(payload,args.out/f"{name}.pt")
        # Scores are staged. No holdout outcomes are read for later model selection.
        save_scores(args.out/f"cal-{name}.jsonl.gz",data.subset(data.members["calibration"]),np.mean(cal,axis=0))
        save_scores(args.out/f"val-{name}.jsonl.gz",data.subset(data.members["validation"]),np.mean(val,axis=0))
        print(f"Staged {name} ({len(models)} members)",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--layers",type=Path,required=True)
    p.add_argument("--assignment",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=6)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--refine-epochs",type=int,default=13)
    p.add_argument("--seeds",type=int,choices=(1,2,3),default=3)
    p.add_argument("--keep",type=int,default=7)
    p.add_argument("--screen-layers",action="store_true")
    p.add_argument("--search-seconds",type=int,default=18000)
    race(p.parse_args())
