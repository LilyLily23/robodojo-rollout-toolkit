#!/usr/bin/env python3
"""E2 —— 离线取峰（offline peak）模式

洞察: 我们的场景是**离线**的（整条 rollout 跑完再决定接管点），
     根本不需要"fire or not"的在线判定 → 覆盖率劣是**部署假设的伪问题**
正确做法: 在整条 episode 的分数序列上取 **argmax**（峰值），那就是接管点
      → 每个方法都 100% 覆盖，比较的是"峰值位置准不准"
"""
import json, math, collections, statistics

ANN=json.load(open('annotations_v3_FINAL.json'))
def rid(k):
    t,s,l=k.split('/'); return f"{t}/s{int(s.replace('selector',''))}/l{int(l.replace('layout',''))}"
MOM={rid(k):(v.get('moments') or [], v.get('L') or 0) for k,v in ANN.items()}
SIDX={}
for line in open('/tmp/rep_series_v3/series_index.jsonl'):
    d=json.loads(line); SIDX[d['rollout_id']]=d
REC=collections.defaultdict(dict)
for line in open('/tmp/rep_series_v3/records.jsonl'):
    r=json.loads(line); REC[r['method']][r['rollout_id']]=r

def parts(mom, L):
    ms=[m for m in mom if isinstance(m.get('t'),(int,float))]
    return (sorted(m['t'] for m in ms if m.get('tier')=='S'),
            sorted(m['t'] for m in ms if m.get('tier')=='N'))

def score(mom, L, tau, tol_frac=0.05):
    Ss,Ns=parts(mom,L)
    if not mom: return None,'nolabel'
    if tau is None: return 0.0,'miss'
    tol=max(5,int(tol_frac*L))
    tN=Ns[0] if Ns else None; tS1=Ss[0] if Ss else None; tSl=Ss[-1] if Ss else None
    if Ss and min(abs(tau-s) for s in Ss)<=tol: return 1.0,'A'
    if tN is not None and tau>=tN:
        frac=(tau-tN)/max(1,L-tN); return 0.90*math.exp(-3.0*frac),'B'
    if tN is None and tSl is not None and tau>tSl:
        frac=(tau-tSl)/max(1,L-tSl); return 0.85*math.exp(-3.0*frac),'C'
    if tS1 is not None and tau<tS1: return 0.0,'D'
    if tS1 is not None and tau<=(tSl or tS1): return 0.6,'E'
    if tN is not None and tau<tN: return 0.0,'D'
    return 0.3,'other'

def peak_tau(method, rid_):
    r=REC[method][rid_]; ex=r.get('extra') or {}
    ser=ex.get('series') or []
    if not ser: return None
    si=SIDX.get(rid_) or {}; qs=si.get('q_steps') or list(range(len(ser)))
    best=max(range(len(ser)), key=lambda i: (ser[i] if ser[i] is not None else -1e9))
    return qs[best] if best < len(qs) else best

SYNTH={'fixed_0.2','fixed_0.35','fixed_0.5','fixed_0.7','episode_len','random','human'}
def main():
    print('=== 离线取峰模式（每方法 100%% 覆盖，比"峰值位置"）===')
    print('%-22s %6s %7s   %s' % ('method','n','mean','档位分布'))
    print('-'*96)
    out={}
    for m in sorted(REC):
        if m in SYNTH or m in ('hindsight_oracle','recover_gate','action_stats'): continue
        vals=[]; tiers=collections.Counter()
        for r_id in REC[m]:
            if r_id not in MOM: continue
            mom,L=MOM[r_id]
            tau=peak_tau(m,r_id)
            sc,t=score(mom,L,tau)
            if sc is None: continue
            vals.append(sc); tiers[t]+=1
        if not vals: continue
        out[m]={'mean':statistics.mean(vals),'tiers':dict(tiers),'n':len(vals)}
        print('%-22s %6d %7.3f   %s' % (m, len(vals), out[m]['mean'],
              ' '.join(f'{k}:{v}' for k,v in sorted(tiers.items(), key=lambda x:-x[1]))))
    json.dump(out, open('/tmp/e2_peak.json','w'), ensure_ascii=False, indent=1)
    print()
    print('=== 排名 ===')
    for m,v in sorted(out.items(), key=lambda x:-x[1]['mean']):
        print('  %-22s %.3f' % (m, v['mean']))
if __name__=='__main__': main()
