#!/usr/bin/env python3
"""E2 三种打分口径对比，帮用户选"""
import json, math, collections, statistics

ANN=json.load(open('annotations_v3_FINAL.json'))
def rid(k):
    t,s,l=k.split('/'); return f"{t}/s{int(s.replace('selector',''))}/l{int(l.replace('layout',''))}"
MOM={rid(k):(v.get('moments') or [], v.get('L') or 0) for k,v in ANN.items()}
REC=collections.defaultdict(dict)
for line in open('/tmp/rep_series_v3/records.jsonl'):
    r=json.loads(line); REC[r['method']][r['rollout_id']]=r

def parts(mom, L):
    ms=[m for m in mom if isinstance(m.get('t'),(int,float))]
    Ss=sorted(m['t'] for m in ms if m.get('tier')=='S')
    Ns=sorted(m['t'] for m in ms if m.get('tier')=='N')
    return Ss, Ns

def score(mom, L, tau, variant, tol_frac=0.05):
    Ss,Ns=parts(mom,L)
    if not mom: return None,'nolabel'
    if tau is None: return 0.0,'miss'
    tol=max(5,int(tol_frac*L))
    tN=Ns[0] if Ns else None; tS1=Ss[0] if Ss else None; tSl=Ss[-1] if Ss else None
    if Ss and min(abs(tau-s) for s in Ss)<=tol: return 1.0,'A'
    if tN is not None and tau>=tN:
        frac=(tau-tN)/max(1,L-tN)
        if variant=='V1': return 0.90,'B'
        if variant=='V2': return 0.90-0.40*min(1,frac),'B'
        return 0.90*math.exp(-3.0*frac),'B'          # V3 指数衰减
    if tN is None and tSl is not None and tau>tSl:
        frac=(tau-tSl)/max(1,L-tSl)
        if variant=='V1': return 0.85,'C'
        if variant=='V2': return 0.85-0.40*min(1,frac),'C'
        return 0.85*math.exp(-3.0*frac),'C'
    if tS1 is not None and tau<tS1: return 0.0,'D'
    if tS1 is not None and tau<=(tSl or tS1): return 0.6,'E'
    if tN is not None and tau<tN: return 0.0,'D'
    return 0.3,'other'

def main():
    print('%-20s %6s   %-14s %-14s %-14s' % ('method','n','V1(原规则)','V2(线性衰减)','V3(指数衰减)'))
    print('-'*78)
    out={}
    for m in sorted(REC):
        vals={v:[] for v in ('V1','V2','V3')}; tiers=collections.Counter()
        for r_id in REC[m]:
            if r_id not in MOM: continue
            mom,L=MOM[r_id]
            r=REC[m][r_id]
            tau=r.get('tau_step') if r.get('fired') else None
            for v in vals:
                sc,t=score(mom,L,tau,v)
                if sc is not None: vals[v].append(sc)
                if v=='V1': tiers[t]+=1
        if not vals['V1']: continue
        ms={v:statistics.mean(vals[v]) for v in vals}
        out[m]={'V1':ms['V1'],'V2':ms['V2'],'V3':ms['V3'],'tiers':dict(tiers),'n':len(vals['V1'])}
        print('%-20s %6d   %-14.3f %-14.3f %-14.3f' % (m, len(vals['V1']), ms['V1'], ms['V2'], ms['V3']))
    json.dump(out, open('/tmp/e2_variants.json','w'), ensure_ascii=False, indent=1)
    print()
    print('=== V3 排序（指数衰减，越晚越差）===')
    for m,v in sorted(out.items(), key=lambda x:-x[1]['V3']):
        print('  %-22s %.3f' % (m, v['V3']))
if __name__=='__main__': main()
