#!/usr/bin/env python3
"""按用户 2026-11-03 02:40 的口径抽取 E 点（E-day）

用户规则:
  通用      : E = 第一个"次优/失败"连续块的 **起点**
  put_bottles: **只认失败块(1)**，次优不介入（该任务特有）
  make_kong  : E < 10 步的 episode **排除**（可能是 robodojo 脚本没推倒第一张牌）
  叠碗/扔瓶  : E 靠后"价值更高"（数据多样性/纠正段更集中）→ 另出 E 的分布供挑选
"""
import json, statistics, collections, os, sys

ROOT='/media/star/Work/Sim/timing_value_rd'
ANN=json.load(open(f'{ROOT}/annotations_v3_FINAL.json'))
def to_rid(k):
    t,s,l=k.split('/'); return f"{t}_s{int(s.replace('selector',''))}_l{int(l.replace('layout',''))}"
DATA={to_rid(k):dict(v,key=k) for k,v in ANN.items()}
ROWS={r['id']:r for r in (json.loads(l) for l in open('/tmp/flora_240.jsonl'))}

def medfilt(x,k=25):
    n=len(x)
    if n==0: return []
    h=k//2
    return [int(statistics.median(x[max(0,i-h):min(n,i+h+1)])) for i in range(n)]

def blocks(series):
    """连续同标签块 → [(start_frame, end_frame, label)]"""
    out=[]
    if not series: return out
    cur=series[0]; st=0
    for i in range(1,len(series)):
        if series[i]!=cur:
            out.append((st,i-1,cur)); cur=series[i]; st=i
    out.append((st,len(series)-1,cur))
    return out

def extract_E(rid, task, min_block=5):
    r=ROWS.get(rid)
    if not r: return None
    v=DATA[rid]; L=v.get('L') or 0
    fs=r.get('frame_scores') or []
    if not fs: return None
    f=medfilt(fs,25)
    n=len(f); scale=L/max(1,n)
    want = (1,) if task=='put_bottles_into_dustbin' else (1,2)
    for a,b,lab in blocks(f):
        if lab in want and (b-a+1)>=min_block:
            return int(a*scale), lab
    return None

def main():
    tasks=sorted(set(v['task'] for v in DATA.values()))
    print('%-26s %6s %6s %6s %10s %12s' % ('task','失败','有E点','占地','E点中位(L%)','排除规则'))
    rows_out=[]
    for t in tasks:
        ks=[k for k,v in DATA.items() if v['task']==t and not v.get('success')]
        got=[]
        for k in ks:
            E=extract_E(k,t)
            if E is None: continue
            L=DATA[k].get('L') or 1
            got.append((k,E[0],E[1],L))
        excl=0
        if t=='make_kong':
            got2=[g for g in got if g[1]>=10]
            excl=len(got)-len(got2); got=got2
        med = statistics.median([g[1]/g[3] for g in got]) if got else float('nan')
        print('%-26s %6d %6d %5.0f%% %9.1f%% %12s' % (
            t.split('_into')[0][:24], len(ks), len(got), 100*len(got)/max(1,len(ks)),
            100*med, ('排除E<10步 %d条'%excl) if excl else '-'))
        for k,E,lab,L in got:
            rows_out.append({'id':k,'task':t,'E':E,'label':lab,'L':L,
                             'E_frac':round(E/L,3),'success':False})
    json.dump(rows_out, open('/tmp/E_points.json','w'), ensure_ascii=False, indent=1)
    print()
    print('=== E 点位置分布（失败 episode，L 归一化）===')
    for t in tasks:
        es=[r['E_frac'] for r in rows_out if r['task']==t]
        if not es: continue
        q=statistics.quantiles(es,n=10) if len(es)>=10 else None
        print('  %-26s n=%2d  min=%.2f p10=%.2f **中位=%.2f** p90=%.2f max=%.2f' % (
            t.split('_into')[0][:24], len(es), min(es), q[0] if q else min(es),
            statistics.median(es), q[8] if q else max(es), max(es)))
    print()
    print('=== 全集统计 ===')
    print('  失败 episode 总数:', sum(1 for v in DATA.values() if not v.get('success')))
    print('  有可用 E 点:', len(rows_out), '(%.0f%%)' % (100*len(rows_out)/180))
    print('  → /tmp/E_points.json')

if __name__=='__main__': main()
