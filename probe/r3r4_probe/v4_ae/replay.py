"""Evaluate the frozen model and verify the causal streaming interface on r3/r4."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic_ns

import numpy as np
import torch

from search_probe import TIE, ae_scores, arguments, evaluate_frozen, forecast, panel, projection, state_signal, summary
from ae_multihorizon import HEADS, Probe
from ae_stream import DetectorAE as ArchivedAE
from features import phase_signal, TASKS
from onset_stream import Detector as V4
from stream_active import snapshot
from token_views import read_tokens
from onset_select import read


class AE(ArchivedAE):
    def __init__(self, release, task):
        self.cfg=json.loads((release/'frozen.json').read_text())
        source=release/'ae.pt'
        if sha256(source.read_bytes()).hexdigest()!=self.cfg['ae_sha256']:
            raise ValueError('Frozen AE weight hash changed')
        pack=torch.load(source,map_location='cpu',weights_only=True)
        self.view=pack['view']; self.task=np.eye(len(TASKS),dtype=np.float32)[TASKS.index(task)]
        self.members=[]; self.states=[]
        for p in pack['members']:
            if pack['schema']=='rd-v4-ae-v2' and tuple(pack['heads'])==HEADS:
                model=Probe(p['dimensions'],pack['kind'],pack['width'])
            elif pack['schema']=='adaptive-v4-ae-v1':
                from ae_train import Head
                model=Head(p['dimension'],pack['kind'])
            else:
                raise ValueError('Unexpected frozen AE checkpoint')
            model.load_state_dict(p['state'])
            self.members.append((model.eval(),p['center'].numpy(),p['scale'].numpy()))
            self.states.append(None)

    def features(self,packet):
        if self.view=='latent':
            keys=('a2','a5','a8','a11','a14','a17','a18')
            values=snapshot(packet,set(keys))
            return np.concatenate([values[k].ravel() for k in keys])
        if self.view=='stage':
            value=read_tokens(packet)
            stage=value['tok_stage'].reshape(3,2,4,64)
            final=value['tok_final'].reshape(4,4,64)
            return np.concatenate((stage[:,1].ravel(),(stage[:,1]-stage[:,0]).ravel(),
                                   (final[-1]-final[0]).ravel(),value['tok_stats']))
        return super().features(packet)


class Detector:
    """One detector per episode. Score only the current aligned query packet."""
    def __init__(self,release,v4,interval,task):
        self.base=V4(v4,interval,task)
        self.ae=AE(release,task)
        self.config=self.ae.cfg
        self.shift=np.float32(self.config['task_shifts'].get(task,0.))
        self.last=None

    def score(self,path,step):
        tick=monotonic_ns()
        base=self.base.score(path,step)
        ae=self.ae.score(path,step)
        projected, state=projection(ae,self.config['form'])
        now=(base['onset_score'],projected)
        old=self.last if self.last is not None else now
        pair=np.asarray((old,now),np.float32).T
        q=float(forecast(pair[0:1],pair[1:2],self.config)[0,-1]-self.shift)
        s=float(state_signal(np.float32(base['interval_score']),state,self.config))
        self.last=now
        onset=q>np.float32(self.config['threshold'])+TIE
        active=s>np.float32(self.config['state_threshold'])+TIE
        return {'onset_score':q,'interval_score':s,'onset_alarm':bool(onset),'interval_alarm':bool(active),
                'alarm':bool(onset|active),'score_ns':monotonic_ns()-tick}


def main(args):
    torch.set_num_threads(1)
    c=json.loads((args.out/'frozen.json').read_text()); card=json.loads((args.v4/'frozen-onset.json').read_text())
    root=next(p for p in args.ae if p.name==c['model'])
    checks=[]
    for phase in ('cal','val'):
        data=panel(args,phase,card); m=data[0]
        ae=ae_scores(root,phase,data[1]); result,q,s,first,active=evaluate_frozen(data,ae,c)
        if phase=='cal' and result!=c['calibration']:
            raise ValueError('Frozen candidate does not reproduce on calibration')
        print(phase,json.dumps(result,allow_nan=False),flush=True)
        alarms=first|active
        if phase=='val':
            baseline={r['id']:r for r in read(args.v4/'validation-onset-scores.jsonl.gz')}
            old=data[1].pack([baseline[r['id']]['alarms'] for r in m.rows]).astype(bool)
            out={'goals':c['goals'],'baseline':summary(m.count(old)),'v4_ae':result}
            baseline_event=(m.masks&old[m.indices,None,:]).any(-1); fresh_event=(m.masks&alarms[m.indices,None,:]).any(-1)
            out['paired_changes']={key:{'gained':int((a&~b).sum()),'lost':int((b&~a).sum())}
                                   for key,a,b in zip(('near','early','wide','wide_early','active'),fresh_event.T,baseline_event.T,strict=True)}
            reports=[]
            for i,r in enumerate(m.rows):
                n=len(r['clocks'])
                reports.append({**{k:r[k] for k in ('id','task','selector','layout','events','clocks','query_frames','success','status')},
                                'onset_score':q[i,:n].tolist(),'interval_score':s[i,:n].tolist(),
                                'onset_alarm':first[i,:n].tolist(),'interval_alarm':active[i,:n].tolist(),'alarm':alarms[i,:n].tolist()})
            (args.out/'validation.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
            with gzip.open(args.out/'validation-queries.jsonl.gz','wt') as h:
                for row in reports:
                    h.write(json.dumps(row,allow_nan=False)+'\n')
        if args.raw is not None:
            latency=[]; total=0; miss=[0,0,0]; error=np.zeros(2)
            rows=m.rows if args.limit is None else m.rows[:args.limit]
            for i,r in enumerate(rows):
                detector=Detector(args.out,args.v4,args.interval,r['task'])
                folder=args.raw/r['id'].split('_',1)[0]/r['task']/f"selector{r['selector']}"/f"layout{r['layout']}"
                for j,step in enumerate(r['clocks']):
                    score=detector.score(folder/'probe/hidden'/f'query-{j:06d}'/'arrays.npz',step)
                    error=np.maximum(error,np.abs([score['onset_score']-q[i,j],score['interval_score']-s[i,j]]))
                    for k,(key,target) in enumerate((('onset_alarm',first),('interval_alarm',active),('alarm',alarms))):
                        miss[k]+=score[key]!=target[i,j]
                    total+=1; latency.append(score['score_ns']/1e6)
                if (i+1)%100==0:
                    print(phase,'replayed',i+1,flush=True)
            record={'partition':phase,'episodes':len(rows),'queries':total,'max_score_error':error.tolist(),
                    'alarm_mismatches':list(map(int,miss)),'cpu_score_ms_p50_p95':np.quantile(latency,[.5,.95]).tolist()}
            if any(miss) or max(error)>5e-5:
                raise ValueError(f'Causal replay differs from frozen logits: {record}')
            checks.append(record); print(record,flush=True)
    if checks:
        (args.out/'stream-check.json').write_text(json.dumps(checks,indent=2)+'\n')


if __name__=='__main__':
    p=arguments()
    p.add_argument('--raw',type=Path)
    p.add_argument('--limit',type=int)
    main(p.parse_args())
