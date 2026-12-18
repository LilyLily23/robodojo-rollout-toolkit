"""Select a frozen V4 + AE probe without opening held-out predictions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'v4'))
from onset_select import cutoff_joint, features, read, read_segment, sum_scores, task_shifts, with_shifts

GOALS={'near':.55,'early':.32,'wide':.60,'wide_early':.42,'active':.90,'off':.08}
TIE=1e-6


class Metrics:
    def __init__(self, rows, width):
        self.rows=rows
        self.indices=[]
        self.masks=[]
        self.valid=np.zeros((len(rows),width),bool)
        self.clean=np.zeros_like(self.valid)
        self.weak=np.zeros_like(self.valid)
        for i,row in enumerate(rows):
            t=np.asarray(row['clocks']); f=np.asarray(row['query_frames']); n=len(t)
            self.valid[i,:n]=True
            known=bool(row['events']) or row['status']=='labeled'
            self.clean[i,:n]=known
            self.weak[i,:n]=row['success'] and not known
            for e in row['events']:
                d=e['a_frame']-f; h=e['a']-t; b=e['b_frame']
                active=(d<=0)&((f<b) if b is not None else True)
                self.indices.append(i)
                pre=(d>=1)&(d<=30); long=(h>=1)&(h<=50)
                near=pre|((d<=0)&(d>=-10)); wide=long|((h<=0)&(h>=-10))
                self.clean[i,:n]&=~(near|active)
                self.masks.append(np.pad(np.stack((near,pre,wide,long,active)),((0,0),(0,width-n))))
        self.indices=np.asarray(self.indices,dtype=int)
        self.masks=np.asarray(self.masks,bool)
        self.known=self.clean.any(1)

    def count(self,alarm):
        self.check(alarm)
        early=alarm&~np.c_[np.zeros(len(alarm),bool),alarm[:,:-1]]
        overlaps=(self.masks&alarm[self.indices,None,:]).any(-1)
        new=(self.masks[:,3,:]&early[self.indices]).any(1)
        return np.r_[overlaps.sum(0),len(overlaps),(alarm&self.clean).any(1).sum(),self.known.sum(),
                     (alarm&self.weak).any(1).sum(),self.weak.any(1).sum(),new.sum()]

    def check(self, alarm):
        if alarm.shape!=self.valid.shape:
            raise ValueError('Alarm does not share the archived query clock')

    def negative(self,scores):
        return np.where(self.clean,scores,-np.inf).max(1)


def summary(x):
    n=dict(zip(('near','early','wide','wide_early','active','events','off','eligible','weak_off','weak','new_wide'),map(int,x),strict=True))
    n['rates']={k:n[k]/max(1,n['events']) for k in ('near','early','wide','wide_early','active','new_wide')}
    for k,d in (('off','eligible'),('weak_off','weak')):
        n['rates'][k]=n[k]/max(1,n[d])
    n['passes']={k:n['rates'][k]<=v if k=='off' else n['rates'][k]>=v for k,v in GOALS.items()}
    return n


def utility(report):
    r=report['rates']
    return (.28*r['near']+.32*r['early']+.15*r['wide']+.25*r['wide_early']+.08*r['new_wide']
            -.95*max(0.,.90-r['active'])-3.5*max(0.,r['off']-.08)-.015*r['weak_off'])


def sigmoid(q):
    return 1./(1.+np.exp(-np.clip(q,-50,50)))


def odds(p):
    p=np.clip(p,1e-5,1-1e-5)
    return np.log(p/(1-p))


def previous(p):
    return np.c_[p[:,:1],p[:,:-1]]


def interval_scores(root, part, metric):
    c=json.loads((root/'interval-checkpoint.json').read_text())
    if part=='val':
        bank={r['id']:r['scores'] for r in read(root/'interval-validation-scores.jsonl.gz')}
        return metric.pack([bank[v['id']] for v in metric.rows]),c['threshold']
    x=np.zeros(metric.valid.shape,np.float32)
    for tag, key, weight in c['recipe']:
        if key!='stop_after_b':
            raise ValueError('Unsupported V3 state readout')
        bank={r['id']:r['scores'] for r in read(root/f'{part}-{tag}.jsonl.gz')}
        a=metric.pack([bank[r['id']]['active'] for r in metric.rows]); b=metric.pack([bank[r['id']]['after_b'] for r in metric.rows])
        x+=np.float32(weight)*(sigmoid(a)-np.float32(.10)*sigmoid(b))
    return x,c['threshold']


def panel(args, phase, card):
    roots={tag:next(p for p in args.v4_scores if (p/f'{phase}-{tag}.gz').is_file()) for tag,_,_ in card['recipe']}
    rows,w,logits=read_segment(phase,roots)
    x=with_shifts(w,sum_scores(features(w,logits),card['recipe']),card['phase_adjustment'])
    iv,cut=interval_scores(args.interval,phase,w)
    return Metrics(rows,w.width),w,x,iv,cut


def ae_scores(root,phase,metric):
    reads={r['id']:np.asarray(r['logits'],np.float32) for r in read(root/f'{phase}.gz')}
    n=next(iter(reads.values())).shape[1]
    return np.stack([metric.pack([reads[v['id']][:,j] for v in metric.rows]) for j in range(n)],axis=-1)


FORMS={3:('short','max','medium','union'),7:('near','early','joint','far','split','union','max')}


def projection(logits, name):
    p=sigmoid(logits)
    if p.shape[-1]==3:
        x,y,z=np.moveaxis(p,-1,0)
        forms={'short':.58*x+.30*y+.12*z,'max':np.maximum.reduce((x,y,z)),
               'medium':.30*x+.48*y+.22*z,'union':1-(1-x)*(1-y)*(1-z)}
        return forms[name],None
    n,e,x,y,z,a,b=np.moveaxis(p,-1,0)
    forms={'near':n,'early':.72*e+.20*n+.08*x,'joint':.55*n+.33*e+.12*np.maximum(x,y),
           'far':.38*np.maximum(y,z)+.38*e+.24*n,'split':np.maximum(.72*n+.28*e,.93*np.maximum(x,y)),
           'union':1-(1-.75*n)*(1-.55*e)*(1-.40*np.maximum(x,y)),
           'max':np.maximum(n,.94*np.maximum.reduce((x,y,z)))}
    return forms[name],a-.08*b


def forecast(v4,ae,cfg):
    alpha=np.float32(cfg['weight']); mode=cfg['fusion']
    if mode=='mean':
        s=(1-alpha)*v4+alpha*ae
    elif mode=='odds':
        s=sigmoid((1-alpha)*odds(v4)+alpha*odds(ae))
    elif mode=='add':
        s=np.maximum(v4,(1-alpha)*v4+alpha*ae-np.float32(cfg.get('slack',.03)))
    elif mode=='branch':
        scale,bias=cfg['ae_affine']
        branch=np.float32(scale)*ae+np.float32(bias-cfg['slack'])
        confirm=np.float32(cfg.get('rise',0.))
        if confirm:
            branch=branch-confirm*np.maximum(previous(branch)-branch,0)
        return np.maximum(v4,branch)
    else:
        raise ValueError(f'Unknown forecast fusion {mode}')
    if cfg.get('rise',0):
        s=s+np.float32(cfg['rise'])*np.maximum(s-previous(s),0)
    return s


def state_signal(v3,state,cfg):
    alpha=np.float32(cfg.get('state_weight',0.))
    if not alpha:
        return v3
    if state is None:
        raise ValueError('Frozen state fusion needs the AE state head')
    return (1-alpha)*v3+alpha*state


def project(panel, recipe, ae):
    q,state=projection(ae,recipe['form'])
    return forecast(panel[2],q,recipe),state_signal(panel[3],state,recipe)


def branch_config(panel, recipe, ae, train):
    if recipe['fusion']!='branch':
        return recipe
    m, _, v4, _, _=panel
    view,_=projection(ae,recipe['form'])
    eligible=m.known&train
    qa=np.quantile(m.negative(v4)[eligible],[.70,.94,.995])
    qb=np.quantile(m.negative(view)[eligible],[.70,.94,.995])
    scale=float(np.clip((qa[-1]-qa[0])/max(.025,qb[-1]-qb[0]),.35,3.5))
    return recipe|{'ae_affine':[scale,float(qa[1]-scale*qb[1])]}


def offsets(m,score,train,forced,strength):
    if not strength:
        return {}
    table=task_shifts([r for i,r in enumerate(m.rows) if train[i]],m.negative(score)[train],forced[train])
    return {str(k):float(v*strength) for k,v in table.items()}


def adjust(score,m,shift):
    return score-np.asarray([shift.get(r['task'],0.) for r in m.rows],np.float32)[:,None]


class FoldSearch:
    def __init__(self,panel):
        self.panel=panel
        m=panel[0]; width=m.valid.shape[1]
        folds=np.asarray([r['fold'] for r in m.rows])
        self.groups=[]
        for k in range(3):
            keep=folds==k
            self.groups.append((keep,Metrics([m.rows[i] for i in np.flatnonzero(keep)],width)))

    def evaluate(self,recipe,ae):
        m=self.panel[0]
        shared=None if recipe['fusion']=='branch' else project(self.panel,recipe,ae)
        if shared is None:
            _, projected_state=projection(ae,recipe['form'])
            state=state_signal(self.panel[3],projected_state,recipe)
        else:
            _,state=shared
        i=state>np.float32(recipe['state_threshold'])+TIE
        forced=(i&m.clean).any(1)
        volumes=[]
        for val,fold in self.groups:
            train=~val
            score=project(self.panel,branch_config(self.panel,recipe,ae,train),ae)[0] if shared is None else shared[0]
            shift=offsets(m,score,train,forced,recipe.get('task_shift',0.))
            part=adjust(score,m,shift) if shift else score
            negatives=m.negative(part)
            cut=cutoff_joint(negatives[train],forced[train],recipe['budget'])
            alarm=((part[val]>np.float32(cut)+TIE)|i[val])&fold.valid
            volumes.append(fold.count(alarm))
        return summary(sum(volumes))


def evaluate_frozen(data, ae, config):
    m=data[0]
    q,s=project(data,config,ae)
    q=adjust(q,m,config['task_shifts'])
    initial=(q>np.float32(config['threshold'])+TIE)&m.valid
    active=(s>np.float32(config['state_threshold'])+TIE)&m.valid
    alarms=initial|active
    return summary(m.count(alarms)),q,s,initial,active


def select(args):
    card=json.loads((args.v4/'frozen-onset.json').read_text()); dev=panel(args,'oof',card)
    keys={p.name:p for p in args.ae}
    data={name:ae_scores(p,'oof',dev[1]) for name,p in keys.items()}
    if len(data)!=len(args.ae):
        raise ValueError('Duplicate AE candidate names')
    cv=FoldSearch(dev); base=dev[4]
    initial=[]; second=[]; third=[]; fourth=[]
    def row(cfg):
        r=cv.evaluate(cfg,data[cfg['model']]); return {'objective':utility(r),'recipe':cfg,'development':r}
    for model,x in data.items():
        for form in FORMS[x.shape[-1]]:
            for weight in (.18,.33,.50,.64):
                for fusion in ('mean','odds','add'):
                    cfg={'model':model,'form':form,'weight':weight,'fusion':fusion,'slack':.045,
                         'state_threshold':base+.008,'budget':.078}
                    initial.append(row(cfg))
    initial.sort(key=lambda x:x['objective'],reverse=True)
    for value in initial[:24]:
        cfg=value['recipe']; has_state=data[cfg['model']].shape[-1]>3
        for budget in (.07,.078,.082):
            for iv in (0.,.014,.024):
                for weight in ((0.,.065,.13) if has_state else (0.,)):
                    second.append(row(cfg|{'state_weight':weight,'state_threshold':base+iv-.28*weight,'budget':budget}))
    second.sort(key=lambda x:x['objective'],reverse=True)
    leaders=sorted(initial[:24]+second[:30],key=lambda x:x['objective'],reverse=True)
    seen=set()
    for result in leaders:
        key=tuple(result['recipe'].items())
        if key in seen:
            continue
        seen.add(key)
        cfg=result['recipe']
        for shift in (.0,.45,.85):
            for strength in (0.,.12,.28):
                variant=cfg|{'task_shift':shift,'rise':strength}
                third.append(row(variant))
        if len(seen)>=24:
            break
    third.sort(key=lambda x:x['objective'],reverse=True)
    for model,x in data.items():
        for form in FORMS[x.shape[-1]]:
            for slip in (-.04,.015,.075):
                for weight in ((0.,.13) if x.shape[-1]>3 else (0.,)):
                    for strength in (0.,.15):
                        fourth.append(row({'model':model,'form':form,'weight':.5,'fusion':'branch','slack':slip,
                                           'state_threshold':base+.014-.28*weight,'budget':.078,'state_weight':weight,
                                           'task_shift':.45,'rise':strength}))
    fourth.sort(key=lambda x:x['objective'],reverse=True)
    best=max((initial[0],second[0],third[0],fourth[0]),key=lambda x:x['objective'])
    for label,rounds in (('fusion',initial),('interval',second),('causal',third),('branch',fourth)):
        r=rounds[0]; print(label,len(rounds),r['recipe'],r['development']['rates'],flush=True)
    c=best['recipe'].copy(); m=dev[0]
    c=branch_config(dev,c,data[c['model']],np.ones(len(m.rows),bool))
    dscore,dstate=project(dev,c,data[c['model']]); forced=((dstate>np.float32(c['state_threshold'])+TIE)&m.clean).any(1)
    shifts=offsets(m,dscore,np.ones(len(m.rows),bool),forced,c.get('task_shift',0.))
    cal=panel(args,'cal',card)
    cal_ae=ae_scores(keys[c['model']],'cal',cal[1])
    cal_score,cal_state=project(cal,c,cal_ae)
    cal_score=adjust(cal_score,cal[0],shifts)
    cal_forced=((cal_state>np.float32(c['state_threshold'])+TIE)&cal[0].clean).any(1)
    threshold=cutoff_joint(cal[0].negative(cal_score),cal_forced,c['budget'])
    pack=keys[c['model']]/'ae.pt'
    c.update({'threshold':threshold,'task_shifts':shifts,'goals':GOALS,'development':best['development'],
              'ae_sha256':sha256(pack.read_bytes()).hexdigest(),'schema':'rd-v4-ae-fusion-v1'})
    c['calibration']=evaluate_frozen(cal,cal_ae,c)[0]
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'frozen.json').write_text(json.dumps(c,indent=2,allow_nan=False)+'\n')
    (args.out/'rounds.json').write_text(json.dumps({k:{'tried':len(xs),'top':xs[:24]} for k,xs in
            (('fusion',initial),('interval',second),('causal',third),('branch',fourth))},indent=2,allow_nan=False)+'\n')
    shutil.copyfile(pack,args.out/'ae.pt')
    print('Frozen config',json.dumps(c,allow_nan=False),flush=True)


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('v4','interval','out'):
        p.add_argument(f'--{key}',type=Path,required=True)
    p.add_argument('--v4-scores',type=Path,nargs='+',required=True)
    p.add_argument('--ae',type=Path,nargs='+',required=True)
    return p


if __name__=='__main__':
    select(arguments().parse_args())
