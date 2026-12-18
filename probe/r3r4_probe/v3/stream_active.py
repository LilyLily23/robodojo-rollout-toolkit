"""Use a frozen A/B detector on a sequence of same-query policy captures."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic_ns

import numpy as np
import torch

from active_model import ActiveNet, Config, HEADS, TASKS
from cache_layers import AE_MAP, VLM_MAP, sketch
from data import bf16_float
from features import history_signal, phase_signal, plan_signal
from prepare import get_modality_features, write_json


def logistic(x):
    return 1./(1.+np.exp(-np.clip(x,-70,70)))


def snapshot(packet,keys):
    available={}
    if keys & {"ae","ae_slots","v12"}:
        names=(keys & {"ae","ae_slots"}) | ({"vlm_mid"} if "v12" in keys else set())
        views={k:v.astype(np.float16) for k,v in get_modality_features(packet,names).items()}
        if "vlm_mid" in views:
            views["v12"]=views.pop("vlm_mid")
        available.update(views)
    more_v=[key for key in keys if key.startswith("v") and key!="v12"]
    if more_v:
        raw=packet["vlm_pooled"]
        for key in more_v:
            dense=key.startswith("vf")
            values=bf16_float(raw[int(key[2:] if dense else key[1:])])
            available[key]=values if dense else sketch(values,VLM_MAP)
    more_a=[key for key in keys if key.startswith("a") and key not in {"ae","ae_slots"}]
    if more_a:
        raw=packet["ae_pooled"]
        for key in more_a:
            dense=key.startswith("af")
            values=bf16_float(raw[int(key[2:] if dense else key[1:])])
            if dense:
                available[key]=values[7:].mean(axis=0)
            else:
                points=np.stack((values[:3].mean(axis=0),values[3:7].mean(axis=0),values[7:].mean(axis=0)))
                available[key]=sketch(points,AE_MAP)
    return available


def transform(available,specs):
    values=[]
    for spec in specs:
        value=available[spec["key"]]
        if spec["part"] is not None:
            value=value[spec["part"]]
        value=np.clip((value.astype(np.float32)-spec["center"])/spec["scale"],-7,7)
        if spec["basis"] is not None:
            value=np.clip(value@spec["basis"]/spec["axis"],-7,7)
        values.append(value)
    return np.concatenate(values)


class View:
    def __init__(self,path,task):
        table="-ridge-" in path.stem or "-tree-" in path.stem
        bundle=torch.load(path,map_location="cpu",weights_only=not table)
        self.config=Config(**bundle["cfg"])
        if tuple(bundle["heads"])!=HEADS:
            raise ValueError(f"Unmatched heads {path}")
        self.spec=[{key:(value.numpy() if torch.is_tensor(value) else value) for key,value in row.items()}
                   for row in bundle["features"]]
        self.keys={r["key"] for r in self.spec}
        self.task=torch.tensor([TASKS.index(task)])
        self.samples=[]
        self.models=[]
        self.state=[None]*len(bundle["members"])
        for member in bundle["members"]:
            if table:
                self.models.append(member)
            else:
                model=ActiveNet(self.config,member["encoder.1.weight"].shape[1])
                model.load_state_dict(member)
                self.models.append(model.eval())

    @torch.inference_mode()
    def infer(self,available,clock):
        value=transform(available,self.spec)
        phase=phase_signal(np.asarray(clock[-1]))
        logits=[]
        if self.config.arch in {"ridge","tree"}:
            self.samples.append(value)
        for i,model in enumerate(self.models):
            if self.config.arch in {"ridge","tree"}:
                x=np.stack(self.samples)
                current=x[-1]
                earlier=x[-2] if len(x)>1 else current
                mean=x.cumsum(axis=0)[-1]/len(x)
                task=np.eye(len(TASKS),dtype=np.float32)[int(self.task[0])]
                features=np.concatenate((current,current-earlier,current-x[0],current-mean,phase,task))
                predicted=(model.decision_function if self.config.arch=="tree" else model.predict)(features[None])[0]
                result=np.zeros(len(HEADS),dtype=np.float32)
                result[0]=predicted
            else:
                scores,self.state[i]=model.step(torch.from_numpy(value)[None,None],torch.from_numpy(phase)[None,None],
                                                self.task,self.state[i])
                result=scores[0,0].numpy()
            logits.append(result)
        return np.mean(logits,axis=0)


class Detector:
    def __init__(self,root,task):
        checkpoint=json.loads((root/"interval-checkpoint.json").read_text())
        self.parts=[]
        self.keys=set()
        for name,formula,weight in checkpoint["recipe"]:
            file=root/f"{name}.pt"
            if sha256(file.read_bytes()).hexdigest()!=checkpoint["model_sha256"][name]:
                raise ValueError(f"Wrong checkpoint checksum: {file}")
            part=View(file,task)
            self.keys|=part.keys
            self.parts.append((part,formula,weight))
        self.cutoff=checkpoint["threshold"]
        self.trail=np.zeros((50,14),dtype=np.float32)
        self.plan=None
        self.clock=[]
        self.previous=[None]*len(self.parts)

    def score(self,path,step):
        start=monotonic_ns()
        if self.clock:
            elapsed=step-self.clock[-1]
            if not 0<elapsed<=50:
                raise ValueError("Query step gap is outside the plan horizon")
            self.trail=np.concatenate((self.trail[elapsed:],self.plan[:elapsed]))
        elif step!=0:
            raise ValueError("Initial step must be zero")
        with np.load(path,allow_pickle=False) as packet:
            current=snapshot(packet,self.keys)
            self.plan=packet["predicted_actions"].astype(np.float32)
        if self.plan.shape!=(50,14):
            raise ValueError("Unexpected plan shape")
        if "plan" in self.keys:
            current["plan"]=plan_signal(self.plan,step)
        if "history" in self.keys:
            current["history"]=history_signal(self.trail,step)
        self.clock.append(step)
        score=0.
        for i,(part,formula,weight) in enumerate(self.parts):
            logits=part.infer(current,self.clock)
            active=logistic(4*(logits[0]-.5)) if part.config.arch=="ridge" else logistic(logits[0])
            result=active
            if formula=="focus_local":
                result=.90*active+.10*logistic(logits[1])
            elif formula=="max_local":
                result=max(active,.89*logistic(logits[1]))
            elif formula=="stop_after_b":
                result=active-.10*logistic(logits[2])
            elif formula=="slope" and self.previous[i] is not None:
                result=active+.12*max(active-self.previous[i],0.)
            self.previous[i]=active
            score+=weight*result
        if not np.isfinite(score):
            raise ValueError("Nonfinite detector score")
        return {"interval_score":float(score),"interval_alarm":bool(score>self.cutoff),
                "score_ns":monotonic_ns()-start}


def verify(root,raw,limit):
    import gzip
    torch.set_num_threads(1)
    name=root/"interval-validation-scores.jsonl.gz"
    with gzip.open(name,"rt") as input:
        rows=[json.loads(line) for line in input]
    if limit:
        rows=rows[:limit]
    errors=[]
    elapsed=[]
    matches=0
    for row in rows:
        parts=row["id"].rsplit("_s",1)[1].split("_l")
        selector,layout=map(int,parts)
        round_id=row["id"].split("_",1)[0]
        task=row["id"].removeprefix(round_id+"_").rsplit("_s",1)[0]
        folder=raw/round_id/task/f"selector{selector}"/f"layout{layout}"
        detector=Detector(root,task)
        for i,(step,expected) in enumerate(zip(row["clock"],row["scores"],strict=True)):
            outcome=detector.score(folder/f"probe/hidden/query-{i:06d}/arrays.npz",step)
            errors.append(abs(outcome["interval_score"]-expected))
            matches+=outcome["interval_alarm"]==bool(expected>detector.cutoff)
            if i:
                elapsed.append(outcome["score_ns"]/1e6)
    max_error=max(errors)
    if max_error>5e-5 or matches!=len(errors):
        raise ValueError(f"Streaming and batch differ: {max_error}, {matches}/{len(errors)} matching alarms")
    out={"episodes":len(rows),"queries":len(errors),"max_score_error":max_error,"identical_alarm_decisions":matches,
         "cpu_scoring_ms":{"p50":float(np.quantile(elapsed,.5)),"p95":float(np.quantile(elapsed,.95))}}
    write_json(root/"interval-stream-check.json",out)
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--limit",type=int)
    a=p.parse_args()
    verify(a.run,a.raw,a.limit)
