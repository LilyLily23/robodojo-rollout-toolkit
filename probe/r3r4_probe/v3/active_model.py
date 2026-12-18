"""Causal active-state heads used for training and runtime scoring."""

from dataclasses import asdict, dataclass
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path[:0]=[str(Path(__file__).resolve().parents[1]/"v2"),str(Path(__file__).resolve().parents[1])]
from features import TASKS

HEADS=("active","recoverable","after_b","terminal","pre_a")


@dataclass(frozen=True)
class Config:
    bank: str
    arch: str="gru"
    width: int=64
    case: float=3.
    bag: float=.6
    weak: float=.12
    extra: float=.45
    rank: float=.30
    lr: float=.0017
    legacy: float=0.
    drop: float=.15

    @property
    def tag(self):
        name=f"{self.bank}-{self.arch}-{self.width}"
        d=asdict(self)
        for k,v in asdict(Config(self.bank)).items():
            if k not in {"bank","arch","width"} and d[k]!=v:
                name+=f"-{k}{d[k]:g}"
        return name


class ActiveNet(nn.Module):
    def __init__(self,config,dim):
        super().__init__()
        self.config=config
        w=config.width
        self.task=nn.Embedding(len(TASKS),8)
        self.encoder=nn.Sequential(nn.Dropout(config.drop/2),nn.Linear(dim,w),nn.LayerNorm(w),nn.GELU())
        if config.arch=="gru":
            self.temporal=nn.GRU(4*w+12,w,batch_first=True)
        elif config.arch=="lstm":
            self.temporal=nn.LSTM(4*w+12,w,batch_first=True)
        elif config.arch=="tcn":
            self.temporal=nn.Sequential(nn.Conv1d(4*w+12,w,3),nn.GELU(),nn.Dropout(config.drop))
        else:
            self.temporal=None
        self.out=nn.Sequential(nn.Linear((5 if self.temporal else 4)*w+12,w),nn.LayerNorm(w),nn.GELU(),
                               nn.Dropout(config.drop),nn.Linear(w,len(HEADS)))

    def forward(self,raw,phase,task):
        now=self.encoder(raw)
        prev=torch.cat((now[:,:1],now[:,:-1]),dim=1)
        context=now.cumsum(dim=1)/torch.arange(1,now.shape[1]+1,device=now.device)[None,:,None]
        x=torch.cat((now,now-prev,now-now[:,:1],now-context,phase,
                     self.task(task)[:,None].expand(-1,now.shape[1],-1)),dim=-1)
        if self.config.arch in {"gru","lstm"}:
            memory,_=self.temporal(x)
        elif self.config.arch=="tcn":
            memory=self.temporal(F.pad(x.transpose(1,2),(2,0))).transpose(1,2)
        else:
            return self.out(x)
        return self.out(torch.cat((x,memory),dim=-1))

    def step(self,raw,phase,task,state=None):
        now=self.encoder(raw)
        if state is None:
            first,prev,running,count,memory=now,now,torch.zeros_like(now),0,None
        else:
            first,prev,running,count,memory=state
        running=running+now
        count+=1
        x=torch.cat((now,now-prev,now-first,now-running/count,phase,self.task(task)[:,None]),dim=-1)
        if self.config.arch in {"gru","lstm"}:
            output,memory=self.temporal(x,memory)
            x=torch.cat((x,output),dim=-1)
        elif self.config.arch=="tcn":
            joint=x if memory is None else torch.cat((memory,x),dim=1)
            memory=joint[:,-2:]
            signal=F.pad(joint.transpose(1,2),(3-joint.shape[1],0))
            x=torch.cat((x,self.temporal(signal).transpose(1,2)),dim=-1)
        return self.out(x),(first,now,running,count,memory)
