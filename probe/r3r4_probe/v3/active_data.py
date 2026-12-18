"""Assemble causal feature banks and A/B losses without validation-group fitting."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.utils.extmath import randomized_svd
import torch

sys.path[:0]=[str(Path(__file__).resolve().parents[1]/"v2"),str(Path(__file__).resolve().parents[1])]
from prepare import layout_key
from features import history_signal, phase_signal, plan_signal, TASKS
from metrics import WEIGHTS
from interval import intervals, observed_clean
from cache_layers import VLM_INDICES, AE_INDICES

# Zero-based capture indices. Final normalized states have index 18.
BANKS={
    "motion":("plan","history"),
    "ae_base":("ae",),
    "ae_tokens":("ae","ae_slots"),
    "ae_layers":("a5","a8","a11","a14","a17","a18"),
    "vlm_mid":("v12",),
    "vlm_layers":("v5","v8","v11","v14","v17","v18"),
    "vlm_pca":("vf5","vf11","vf17","vf18"),
    "mixed":("v5","v11","v17","a5","a11","a17","plan","history"),
    "mixed_pca":("vf5","vf11","vf17","af5","af11","af17","plan","history","ae_slots"),
    "early_visual":("v2","v5","v8","plan","history"),
    "late_visual":("v11","v14","v17","v18","plan","history"),
}


class ActiveData:
    def __init__(self,cache,layers,assignment):
        self.manifest=json.loads((cache/"manifest.json").read_text())
        self.rows=self.manifest["episodes"]+self.manifest["legacy_episodes"]
        self.n_recent=len(self.manifest["episodes"])
        assignment=json.loads(assignment.read_text())
        rules={tuple(key):name for name,keys in assignment.items() for key in keys}
        if len(rules)!=sum(len(keys) for keys in assignment.values()):
            raise ValueError("Duplicate split layout")
        self.members={name:np.array([i for i,r in enumerate(self.rows[:self.n_recent]) if rules[layout_key(r)]==name],dtype=int)
                      for name in ("fit","calibration","validation")}
        self.legacy=np.array([i for i,r in enumerate(self.rows) if i>=self.n_recent and rules[layout_key(r)]=="fit"],dtype=int)
        self.lengths=np.array([len(r["clocks"]) for r in self.rows])
        self.clock=np.concatenate([r["clocks"] for r in self.rows])
        self.offsets=np.r_[0,np.cumsum(self.lengths)]
        self.n_queries=int(self.offsets[self.n_recent])
        self.T=int(self.lengths.max())
        self.phase=torch.from_numpy(self.pad(phase_signal(self.clock)))
        self.task=torch.tensor([TASKS.index(r["task"]) for r in self.rows])
        self.success=np.array([r["success"] for r in self.rows])
        self.is_legacy=np.arange(len(self.rows))>=self.n_recent
        self.parts={name:np.load(cache/f"{name}.npy",mmap_mode="r") for name in ("ae","ae_slots")}
        self.parts["v12"]=np.load(cache/"vlm_mid.npy",mmap_mode="r")
        self.layers={}
        if layers is not None:
            if json.loads((layers/"layout.json").read_text())["queries"]!=self.n_queries:
                raise ValueError("Incomplete layer cache")
            self.layers={k:np.load(layers/f"{k}.npy",mmap_mode="r") for k in ("vlm_sketch","ae_sketch","vlm_full","ae_full")}
            if any(len(x)!=self.n_queries for x in self.layers.values()):
                raise ValueError("Layer cache query count mismatch")
        plan=np.load(cache/"action.npy",mmap_mode="r")
        q=self.clock[:self.n_queries]
        previous=np.empty_like(plan)
        previous[1:]=plan[:-1]
        previous[q==0]=0
        old=np.load(cache/"legacy_action_history.npy",mmap_mode="r")
        self.parts["plan"]=plan_signal(plan,q)
        self.parts["history"]=np.concatenate((history_signal(previous,q),history_signal(old,self.clock[self.n_queries:])))
        self.targets=self.build_targets()
        self.feature_cache={}

    def subset(self,ids):
        return [self.rows[int(i)] for i in ids]

    def folds(self,k):
        return [self.members["fit"][np.array([(self.rows[i]["fold"]==k)==same for i in self.members["fit"]])]
                for same in (False,True)]

    def query_ids(self,ids):
        return np.concatenate([np.arange(self.offsets[i],self.offsets[i+1]) for i in ids])

    def pad(self,v):
        size=len(self.rows) if len(v)==self.offsets[-1] else self.n_recent
        if len(v)!=self.offsets[size]:
            raise ValueError("Input has wrong query count")
        out=np.zeros((size,self.T,*v.shape[1:]),dtype=v.dtype)
        for i in range(size):
            out[i,:self.lengths[i]]=v[self.offsets[i]:self.offsets[i+1]]
        return out

    def build_targets(self):
        n=len(self.rows)
        y=np.zeros((n,self.T,5),dtype=np.float32)
        w=np.zeros_like(y)
        event_mask=np.zeros((n,max(len(r["events"]) for r in self.rows),self.T),dtype=bool)
        clean=np.zeros((n,self.T),dtype=bool)
        recoverable=np.zeros(event_mask.shape[:2],dtype=bool)
        confidence=np.zeros(n,dtype=np.float32)
        weak_empty=np.zeros((n,self.T),dtype=bool)
        for i,r in enumerate(self.rows):
            q=np.asarray(r["clocks"])
            steps=len(q)
            segment=intervals(r)
            active=segment.any(axis=0)
            valid_negative=observed_clean(r,segment)
            clean[i,:steps]=valid_negative
            weak_empty[i,:steps]=r["status"]=="automatic" and r["success"] and not len(segment)
            event_mask[i,:len(segment),:steps]=segment
            confidence[i]=WEIGHTS[r["status"]]
            y[i,:steps,0]=active
            w[i,:steps,(0,1,2,4)]=(valid_negative|active)*confidence[i]
            y[i,:steps,3]=not r["success"]
            w[i,:steps,3]=1.
            local=np.zeros(steps,bool)
            for k,e in enumerate(r["events"]):
                short=e["b"] is not None or r["success"]
                recoverable[i,k]=short
                if short:
                    local|=segment[k]
                if e["b"] is not None:
                    y[i,:steps,2]=np.maximum(y[i,:steps,2],((q>=e["b"])&(q<e["b"]+100)&~active))
                y[i,:steps,4]=np.maximum(y[i,:steps,4],((q<e["a"])&(q>=e["a"]-50)&~active))
            y[i,:steps,1]=local
            w[i,:steps,1]*=(~active|local)
        return tuple(torch.from_numpy(x) for x in (y,w,event_mask,clean,recoverable,confidence,weak_empty))

    def raw(self,key):
        if key in self.parts:
            return self.parts[key]
        if key.startswith("vf"):
            return self.layers["vlm_full"][:,VLM_INDICES.index(int(key[2:]))]
        if key.startswith("af"):
            return self.layers["ae_full"][:,AE_INDICES.index(int(key[2:]))]
        if key.startswith("v"):
            return self.layers["vlm_sketch"][:,int(key[1:])]
        if key.startswith("a"):
            return self.layers["ae_sketch"][:,int(key[1:])]
        raise KeyError(key)

    def input(self,bank,fit,partition):
        ident=bank,partition
        if ident in self.feature_cache:
            return self.feature_cache[ident]
        keys=BANKS.get(bank,(bank,))
        q=self.query_ids(fit)
        sample=np.random.default_rng(4234).choice(q,min(3200,len(q)),replace=False)
        values=[]
        specs=[]
        for key in keys:
            raw=self.raw(key)
            if key=="history" and bank!="history":
                raw=raw[:self.n_queries]
            parts=raw.shape[1] if raw.ndim==3 else 1
            for j in range(parts):
                part=raw[:,j] if parts>1 else raw
                source=part[sample].astype(np.float32)
                center=source.mean(axis=0)
                std=source.std(axis=0)
                scale=np.maximum(std,max(float(np.median(std)*.10),1e-6))
                reduce=(48 if key.startswith("vf") else 64 if key.startswith("af") or key in ("ae","ae_slots","v12") else 0)
                basis=None
                axis=None
                if reduce:
                    raw_normalized=np.clip((source-center)/scale,-7.,7.)
                    _,d,V=randomized_svd(raw_normalized,n_components=reduce,n_iter=2,random_state=2027)
                    basis=V.T.astype(np.float32)
                    axis=np.maximum(d/len(source)**.5,.08)
                data=np.clip((part.astype(np.float32)-center)/scale,-7.,7.)
                if basis is not None:
                    data=np.clip((data@basis)/axis,-7.,7.)
                values.append(data)
                specs.append({"key":key,"part":j if parts>1 else None,"center":center,"scale":scale,"basis":basis,"axis":axis})
        if len({len(v) for v in values})!=1:
            values=[v[:self.n_queries] for v in values]
        out=torch.from_numpy(self.pad(np.concatenate(values,axis=1)))
        self.feature_cache[ident]=(out,specs)
        return out,specs
