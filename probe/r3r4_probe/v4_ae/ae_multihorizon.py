"""Fit AE-only readout heads on the frozen V4 development split."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'adaptive_v4'))
from ae_train import ActiveData, data_features, materialize as old_view, write_scores

HEADS = ('near', 'early', 'step1_10', 'step11_25', 'step26_50', 'active', 'recovered')


class Probe(nn.Module):
    def __init__(self, dimensions, kind, width):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(dimensions,width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(.14))
        self.core = nn.GRU(width,width,batch_first=True) if kind == 'gru' else None
        self.out = nn.Sequential(nn.LayerNorm(width),nn.Dropout(.24), nn.Linear(width,len(HEADS)))

    def forward(self, values, state=None):
        x = self.encode(values)
        if self.core is not None:
            x, state = self.core(x,state)
        return self.out(x), state


def materialize(data, args):
    if args.view in ('pooled','layers','tokens'):
        return old_view(data,args)
    if args.view == 'latent':
        raw=np.concatenate([data.raw(k)[:data.n_queries].reshape(data.n_queries,-1)
                            for k in ('a2','a5','a8','a11','a14','a17','a18')],axis=-1)
        return raw.astype(np.float32)
    stage=np.load(args.tokens/'tok_stage.npy',mmap_mode='r').reshape(data.n_queries,3,2,4,64)
    final=np.load(args.tokens/'tok_final.npy',mmap_mode='r').reshape(data.n_queries,4,4,64)
    summary=np.load(args.tokens/'tok_stats.npy',mmap_mode='r')
    return np.concatenate((stage[:,:,1].reshape(data.n_queries,-1), (stage[:,:,1]-stage[:,:,0]).reshape(data.n_queries,-1),
                           (final[:,-1]-final[:,0]).reshape(data.n_queries,-1),summary),axis=-1)


def target(data):
    y = np.zeros((data.n_recent,data.T,len(HEADS)), dtype=np.float32)
    known = np.zeros(y.shape[:2],dtype=np.float32)
    nearby = np.zeros_like(known)
    for i,row in enumerate(data.rows[:data.n_recent]):
        if not row['events'] and row['status']!='labeled':
            continue
        frame=np.asarray(row['query_frames']); step=np.asarray(row['clocks']); n=len(step)
        known[i,:n]={'labeled':1.,'automatic':.65,'pending':.37}[row['status']]
        for event in row['events']:
            d=event['a_frame']-frame; h=event['a']-step; b=event['b_frame']
            active=(d<=0)&((frame<b) if b is not None else True)
            after=(frame>=b)&(frame<=b+60) if b is not None else np.zeros(n,bool)
            flags=np.stack(((d>=-10)&(d<=30),(d>=1)&(d<=30),(h>=1)&(h<=10),(h>=11)&(h<=25),
                            (h>=26)&(h<=50),active,after),axis=-1)
            y[i,:n]=np.maximum(y[i,:n],flags)
            nearby[i,:n]=np.maximum(nearby[i,:n],(d>=-15)&(d<=65))
    return tuple(torch.from_numpy(x) for x in (y,known,nearby))


def infer(model,x,ids):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(x[b])[0].numpy() for b in np.array_split(ids,(len(ids)+63)//64)])


def fit(data, raw, args, labels, train, refs, seed):
    torch.manual_seed(seed)
    random=np.random.default_rng(seed)
    x, center, scale=data_features(raw,data,train)
    y, known, nearby=labels
    model=Probe(x.shape[-1],args.kind,args.width)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.025)
    fraction=(y[train]*known[train][...,None]).sum((0,1))/known[train].sum()
    balance=((1-fraction)/fraction.clamp_min(.003)).pow(args.balance).clamp(1,12)
    weights = torch.tensor([1.3,1.45,1.20,1.0,.95,.63,.22])
    is_success=torch.as_tensor(data.success[:data.n_recent])
    for _ in range(args.epochs):
        model.train()
        for ids in np.array_split(random.permutation(train),(len(train)+47)//48):
            out,_=model(x[ids]); true=y[ids]; certainty=known[ids]
            element=F.binary_cross_entropy_with_logits(out,true,pos_weight=balance,reduction='none')
            if args.focal:
                pr=torch.sigmoid(out.detach())
                difficult=torch.where(true>0,1-pr,pr).pow(args.focal)
                element=element*(.25+.75*difficult)
            # Transitions and autonomous recovery are underrepresented among high-scoring episodes.
            event = 1 + args.transition*nearby[ids][...,None] + .30*is_success[ids,None,None]*true
            value = (element*event*weights).mean(-1)
            loss=(value*certainty).sum()/certainty.sum().clamp_min(1)
            if args.tail:
                clean = (certainty>0)&~nearby[ids].bool()&~true[...,5].bool()
                tail = torch.logsumexp(out[...,:5].amax(-1).masked_fill(~clean,-20)*2,dim=1)*.5
                loss=loss+args.tail*F.softplus(tail[clean.any(1)]).sum()/clean.any(1).sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
    weights={'state':model.state_dict(),'center':torch.from_numpy(center),'scale':torch.from_numpy(scale),'dimensions':x.shape[-1]}
    return {name:infer(model,x,ids) for name,ids in refs.items()},weights


def run(args):
    torch.set_num_threads(args.threads)
    data=ActiveData(args.cache,args.layers,args.assignment)
    raw=materialize(data,args)
    labels=target(data)
    args.out.mkdir(parents=True,exist_ok=False)
    seeds=(1823,4211)[:args.seeds]
    index=[]; predictions=[]
    for fold in range(3):
        train, dev=data.folds(fold)
        pred=[fit(data,raw,args,labels,train,{'dev':dev},s)[0]['dev'] for s in seeds]
        index.extend(dev); predictions.extend(np.mean(pred,axis=0))
        print(args.out.name,'fold',fold,'complete',flush=True)
    write_scores(args.out/'oof.gz',data,index,predictions)
    refs={part:data.members[tag] for part,tag in (('cal','calibration'),('val','validation'))}
    outputs=[fit(data,raw,args,labels,data.members['fit'],refs,s) for s in seeds]
    for key,ids in refs.items():
        write_scores(args.out/f'{key}.gz',data,ids,np.mean([p[key] for p,_ in outputs],axis=0))
    torch.save({'schema':'rd-v4-ae-v2','heads':HEADS,'view':args.view,'kind':args.kind,'width':args.width,
                'members':[m for _,m in outputs]},args.out/'ae.pt')
    print(args.out.name,'frozen weights complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('out','cache','layers','tokens','assignment'):
        p.add_argument(f'--{name}',type=Path,required=True)
    p.add_argument('--view',choices=('pooled','layers','tokens','latent','stage'),required=True)
    p.add_argument('--kind',choices=('gru','mlp'),default='gru')
    p.add_argument('--width',type=int,default=64)
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--seeds',type=int,choices=(1,2),default=2)
    p.add_argument('--focal',type=float,default=.25)
    p.add_argument('--balance',type=float,default=.55)
    p.add_argument('--transition',type=float,default=.33)
    p.add_argument('--tail',type=float,default=.06)
    p.add_argument('--lr',type=float,default=.0012)
    run(p.parse_args())
