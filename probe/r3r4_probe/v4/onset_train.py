"""Train onset-specific heads on exact frame windows with grouped out-of-fold selection."""
import argparse
from dataclasses import asdict, dataclass, replace
import gzip
import json
from math import ceil
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import RidgeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v3"))
from active_data import ActiveData, BANKS, TASKS
from active_model import ActiveNet, Config
from prepare import write_json
from onset_metric import Windows

BANKS.update({
    "vmotion":("v12","plan","history"),
    "v9motion":("v9","plan","history"),
    "vmix":("v9","v12","v17","plan","history"),
    "ae_mix":("ae","a9","a10","a11","plan","history"),
    "v_ae":("v9","v12","a9","a10","ae","plan","history"),
    "pose_motion":("telemetry","plan","history"),
    "pose_vlm":("telemetry","v12","plan","history"),
    "pose_mixed":("telemetry","v9","v12","a10","plan","history"),
    "phase_only":("clock_features",),
    "phase_v9":("clock_features","v9","plan","history"),
    "phase_vlm":("clock_features","v12","plan","history"),
    "phase_pose":("clock_features","telemetry","v9","v12","a10","plan","history"),
})
HEADS=("near","early","post10","pre50","active")
SEEDS=(57,193,413)


@dataclass(frozen=True)
class Trial:
    bank: str
    architecture: str="gru"
    width: int=64
    bag: float=.35
    weak: float=.12
    early: float=.8
    learn: float=.0015
    drop: float=.16
    transition: float=.25
    smooth: float=0.

    @property
    def name(self):
        base=f"{self.bank}-{self.architecture}-{self.width}"
        for key,value in asdict(self).items():
            if key not in {"bank","architecture","width"} and value!=getattr(Trial(self.bank),key):
                base+=f"-{key}{value:g}"
        return base


def targets(data):
    y=np.zeros((data.n_recent,data.T,len(HEADS)),dtype=np.float32)
    w=np.zeros_like(y)
    transition=np.zeros(y.shape[:2],dtype=bool)
    shoulder=np.zeros_like(y)
    confidence={"labeled":1.,"automatic":.70,"pending":.35}
    for i,r in enumerate(data.rows[:data.n_recent]):
        frames=np.asarray(r["query_frames"])
        length=len(frames)
        if not r["events"] and r["status"]!="labeled":
            continue
        active=np.zeros(length,bool)
        for ev in r["events"]:
            delta=ev["a_frame"]-frames
            a,b=ev["a_frame"],ev["b_frame"]
            flags=np.stack(((delta>=-10)&(delta<=30),(delta>=1)&(delta<=30),
                            (delta>=-10)&(delta<=0),(delta>=1)&(delta<=51),
                            (frames>=a)&((frames<b) if b is not None else True)),axis=-1)
            y[i,:length]=np.maximum(y[i,:length],flags)
            support=np.stack((np.clip(1-np.abs(delta-10)/42,0,1),
                              np.clip(1-np.abs(delta-14)/35,0,1),
                              np.clip(1-np.abs(delta+5)/22,0,1),
                              np.zeros(length),np.zeros(length)),axis=-1)
            shoulder[i,:length]=np.maximum(shoulder[i,:length],support)
            active|=flags[:,4]
            transition[i,:length]|=(delta>=-30)&(delta<=70)
        w[i,:length]=confidence[r["status"]]
        # Late active observations are informative for the active head. The onset
        # heads learn from real near-boundary samples and all observable off-event samples.
        for head in range(4):
            w[i,:length,head]*=np.where(active & (y[i,:length,head]==0),.30,1.)
        if r["success"]:
            w[i,:length]*=np.where(y[i,:length]>0,1.45,1.)
    weak=np.zeros(y.shape[:2],bool)
    for i,r in enumerate(data.rows[:data.n_recent]):
        if r["success"] and r["status"]=="automatic" and not r["events"]:
            weak[i,:len(r["clocks"])]=True
    return tuple(torch.from_numpy(x) for x in (y,w,transition,weak,shoulder))


def clock_features(clock):
    value=np.asarray(clock,dtype=np.float32)[...,None]/50.
    knots=np.arange(22,dtype=np.float32)
    return np.clip(1.-np.abs(value-knots),0.,1.)


def feature_matrix(x,data,ids):
    z=x[ids].numpy()
    prior=np.concatenate((z[:,:1],z[:,:-1]),axis=1)
    count=np.arange(1,z.shape[1]+1,dtype=np.float32)[None,:,None]
    task=np.eye(len(TASKS),dtype=np.float32)[data.task[ids].numpy()]
    phase=data.phase[ids].numpy()
    clock=np.floor(np.arange(z.shape[1])[None,:,None]/2).astype(int)[0,:,0]
    phase_cat=np.broadcast_to(np.eye(max(clock)+1,dtype=np.float32)[clock],(*z.shape[:2],max(clock)+1))
    group=np.broadcast_to(task[:,None],(*z.shape[:2],len(TASKS)))
    return np.concatenate([z,z-prior,z-z[:,:1],z-z.cumsum(axis=1)/count,phase,phase_cat,group],axis=2)


def infer(model, trial, x, data, ids):
    if trial.architecture in {"tree","ridge"}:
        results=[]
        for block in np.array_split(ids,ceil(len(ids)/96)):
            value=feature_matrix(x,data,block)
            out=np.stack([m.decision_function(value.reshape(-1,value.shape[-1])) for m in model],axis=-1)
            results.append(out.reshape(*value.shape[:2],len(HEADS)).astype(np.float32))
        return np.concatenate(results)
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(x[i],data.phase[i],data.task[i]).numpy()
                               for i in np.array_split(ids,ceil(len(ids)/104))])


def stable_prob(x):
    return 1./(1.+np.exp(-np.clip(x,-70,70)))


def default_score(logits):
    p=stable_prob(logits)
    return .64*p[...,0]+.36*p[...,1]


def train(data,supervision,cfg,ids,dev,partition,seed,epochs):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    x,spec=data.input(cfg.bank,ids,partition)
    target,weight,transition,weak,shoulder=supervision
    target=target[ids]
    if cfg.smooth:
        if cfg.architecture in {"ridge","tree"}:
            raise ValueError("Soft labels require a neural probe")
        target=torch.maximum(target,shoulder[ids]*cfg.smooth)
    weight=weight[ids].clone()+weak[ids,:,None]*cfg.weak
    weight[:,:,:4]*=1.+cfg.transition*transition[ids,:,None]
    positive=(target*weight).sum((0,1))
    negative=((1-target)*weight).sum((0,1))
    class_balance=(negative/positive.clamp_min(1)).clamp(1,18)
    scale=((negative+class_balance*positive)/len(ids)).clamp_min(.001)
    heads=torch.tensor([1.,cfg.early,.40,.30,.25])
    evaluator=Windows(data.subset(dev),data.T) if dev is not None else None
    if cfg.architecture in ("tree","ridge"):
        feature=feature_matrix(x,data,ids)
        bank=[]
        for j in range(len(HEADS)):
            y,w=target[:,:,j].numpy(),weight[:,:,j].numpy()
            take=w>0
            chosen=w[take]*np.where(y[take]>0,float(class_balance[j]),1.)
            if cfg.architecture=="tree":
                m=HistGradientBoostingClassifier(max_iter=cfg.width,learning_rate=.07,max_leaf_nodes=15,
                                                 l2_regularization=2.,min_samples_leaf=20,random_state=seed)
            else:
                m=RidgeClassifier(alpha=cfg.width)
            m.fit(feature[take],y[take],sample_weight=chosen)
            bank.append(m)
        out=infer(bank,cfg,x,data,dev) if dev is not None else None
        log=[] if out is None else [{"epoch":1,**evaluator.assess(default_score(out))}]
        return bank,spec,out,log
    model=ActiveNet(Config(cfg.bank,arch=cfg.architecture,width=cfg.width,drop=cfg.drop),x.shape[-1])
    adam=torch.optim.AdamW(model.parameters(),lr=cfg.learn,weight_decay=.024)
    bce=nn.BCEWithLogitsLoss(reduction="none",pos_weight=class_balance)
    clean_np=Windows(data.subset(ids),data.T).clean
    clean=torch.from_numpy(clean_np)
    top=-np.inf
    chosen=logits=None
    trace=[]
    for epoch in range(1,epochs+1):
        model.train()
        for batch in np.array_split(rng.permutation(len(ids)),ceil(len(ids)/64)):
            labels=target[batch]
            sample_weight=weight[batch]
            index=ids[batch]
            out=model(x[index],data.phase[index],data.task[index])
            loss=((bce(out,labels)*sample_weight).sum((0,1))*heads/scale).sum()/len(batch)
            if cfg.bag:
                # Calibrate to episode-level cost with hard clean queries, and
                # preserve near-boundary positives even when they are rare.
                clear=clean[batch]
                max_negative=out[...,0].masked_fill(~clear,-25.).amax(1)
                valid_negative=clear.any(1)
                core=(F.softplus(max_negative)*valid_negative).sum()/valid_negative.sum().clamp_min(1)
                for head,mass in ((0,1.),(1,.68)):
                    mask=labels[...,head]>=.999
                    sharp=(F.softplus(-out[...,head])*sample_weight[...,head]*mask).sum()
                    core+=mass*sharp/(sample_weight[...,head]*mask).sum().clamp_min(1.)
                loss+=cfg.bag*core
            adam.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),4.)
            adam.step()
        if evaluator is not None:
            out=infer(model,cfg,x,data,dev)
            record={"epoch":epoch,**evaluator.assess(default_score(out))}
            trace.append(record)
            if record["objective"]>top:
                top=record["objective"]
                chosen={k:v.detach().clone() for k,v in model.state_dict().items()}
                logits=out
    if chosen is not None:
        model.load_state_dict(chosen)
    return model,spec,logits,trace


def save_scores(path,rows,scores):
    with gzip.open(path,"wt") as f:
        for row,score in zip(rows,scores,strict=True):
            data={k:row[k] for k in ("id","clocks","query_frames","events","task","selector","layout","fold","success","status")}
            data["logits"]=score[:len(row["clocks"])].tolist()
            f.write(json.dumps(data,ensure_ascii=False,allow_nan=False)+"\n")


def run(args):
    torch.set_num_threads(args.threads)
    data=ActiveData(args.cache,args.layers,args.assignment)
    if args.telemetry:
        tracking=np.load(args.telemetry,mmap_mode="r")
        if tracking.shape!=(data.n_queries,116):
            raise ValueError("Telemetry does not match the frozen query stream")
        data.parts["telemetry"]=tracking
    data.parts["clock_features"]=clock_features(data.clock[:data.n_queries])
    sup=targets(data)
    args.out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    scores={}
    records={}
    models={}
    choices=[
        Trial("motion","ridge",75),Trial("motion","tree",85),Trial("motion","gru"),
        Trial("vlm_mid","mlp"),Trial("vlm_mid","lstm"),Trial("vmotion","gru"),Trial("vmotion","tcn"),
        Trial("v9motion","gru"),Trial("vlm_layers","gru"),Trial("vlm_pca","lstm"),Trial("vmix","gru"),
        Trial("ae_base","gru"),Trial("ae_layers","gru"),Trial("ae_mix","gru"),Trial("v_ae","gru"),
        Trial("vmotion","gru",bag=0),Trial("v_ae","gru",early=1.6,weak=.06),
        Trial("v_ae","mlp",bag=.7),
    ]
    families=("motion","ae","vlm","v_ae")
    if args.telemetry:
        choices=[Trial("pose_motion","tree",85),Trial("pose_motion","gru"),Trial("pose_vlm","mlp"),
                 Trial("pose_vlm","gru"),Trial("pose_mixed","gru"),Trial("pose_mixed","tcn"),
                 Trial("pose_mixed","lstm",width=80),Trial("pose_vlm","gru",early=1.5,weak=.06)]
        families=("pose_motion","pose_vlm","pose_mixed")
    if args.focus:
        if not args.telemetry:
            raise ValueError("Focus portfolio requires the causal telemetry cache")
        choices=[Trial("phase_only","mlp",48),Trial("phase_v9","gru",48,bag=.7,weak=.22,early=1.15),
                 Trial("phase_v9","gru",64,bag=.7,weak=.22,early=1.15,smooth=.34),
                 Trial("phase_vlm","lstm",64,bag=.65,weak=.22,smooth=.28),
                 Trial("phase_pose","lstm",64,bag=.60,weak=.20,smooth=.22),
                 Trial("phase_pose","tcn",64,bag=.65,weak=.20,early=1.5),
                 Trial("v9motion","gru",80,bag=.65,weak=.20,smooth=.35,early=1.4),
                 Trial("vmotion","lstm",80,bag=.65,weak=.20,smooth=.35,early=1.4),
                 Trial("v_ae","lstm",80,bag=.65,weak=.20,smooth=.25,early=1.2)]
        families=("phase_only","phase_v","phase_pose","v9motion")
    def fit_one(cfg,fold,epochs):
        if time.monotonic()-start>args.seconds:
            raise TimeoutError("Search deadline reached")
        ids,dev=data.folds(fold)
        _,_,score,trace=train(data,sup,cfg,ids,dev,f"f{fold}",SEEDS[0],epochs)
        best=max(trace,key=lambda x:x["objective"])
        records.setdefault(cfg.name,{})[str(fold)]={"best":best,"trace":trace}
        scores[cfg.name,fold]=score
        models[cfg.name]=cfg
        print(f"{cfg.name} f{fold} {best}",flush=True)
        write_json(args.out/"search.json",records)
    for cfg in choices:
        fit_one(cfg,0,args.epochs)
    best=lambda name:float(np.mean([r["best"]["objective"] for r in records[name].values()]))
    order=sorted(records,key=best,reverse=True)
    finalists=list(dict.fromkeys(order[:(5 if args.telemetry else 8)]+[next(n for n in order if n.startswith(group))
                                                                    for group in families]))
    for name in finalists:
        for fold in (1,2): fit_one(models[name],fold,args.epochs)
    best_new=sorted(finalists,key=best,reverse=True)[:3]
    for name in ([] if args.telemetry else best_new):
        old=models[name]
        if old.architecture in {"tree","ridge"}:
            continue
        for cfg in (replace(old,width=96,early=1.4,learn=.0011),replace(old,weak=.22,transition=.65,bag=.75),
                    replace(old,early=.45,drop=.27,learn=.00085)):
            for fold in range(3):fit_one(cfg,fold,args.refine)
            finalists.append(cfg.name)
    ranked=sorted(finalists,key=best,reverse=True)
    finalists=list(dict.fromkeys(ranked[:args.keep]+[next(n for n in ranked if n.startswith(group)) for group in families]))
    write_json(args.out/"frozen-models.json",{"ranking":[[n,best(n)] for n in ranked],"materialized":finalists})
    for name in finalists:
        cfg=models[name]
        oof=[]
        dev_rows=[]
        for fold in range(3):
            oof.extend(scores[name,fold])
            dev_rows.extend(data.subset(data.folds(fold)[1]))
        save_scores(args.out/f"oof-{name}.gz",dev_rows,oof)
        fit=data.members["fit"]
        epochs=max(3,int(np.median([r["best"]["epoch"] for r in records[name].values()])))
        params=[]
        cal_scores=[]
        val_scores=[]
        for seed in (SEEDS[:1] if cfg.architecture in ("tree","ridge") else SEEDS[:args.seeds]):
            model,spec,_,_=train(data,sup,cfg,fit,None,"full",seed,epochs)
            x,_=data.input(cfg.bank,fit,"full")
            cal_scores.append(infer(model,cfg,x,data,data.members["calibration"]))
            val_scores.append(infer(model,cfg,x,data,data.members["validation"]))
            params.append(model if cfg.architecture in ("tree","ridge") else model.state_dict())
        torch.save({"trial":asdict(cfg),"heads":HEADS,"epochs":epochs,"models":params,
                    "features":[{k:torch.from_numpy(v) if isinstance(v,np.ndarray) else v for k,v in q.items()} for q in spec]},
                   args.out/f"{name}.pt")
        save_scores(args.out/f"cal-{name}.gz",data.subset(data.members["calibration"]),np.mean(cal_scores,axis=0))
        save_scores(args.out/f"val-{name}.gz",data.subset(data.members["validation"]),np.mean(val_scores,axis=0))
        print(f"Frozen {name}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("cache","layers","assignment","out"):p.add_argument(f"--{key}",type=Path,required=True)
    p.add_argument("--threads",type=int,default=6)
    p.add_argument("--epochs",type=int,default=11)
    p.add_argument("--refine",type=int,default=15)
    p.add_argument("--keep",type=int,default=9)
    p.add_argument("--seeds",type=int,default=3)
    p.add_argument("--seconds",type=int,default=17200)
    p.add_argument("--telemetry",type=Path)
    p.add_argument("--focus",action="store_true")
    run(p.parse_args())
