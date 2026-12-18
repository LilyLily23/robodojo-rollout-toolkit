#!/usr/bin/env python3
"""E2 区间式评测（v3 标注）—— 修正版
v1 的错误: 用 theta 重新阈值化 → 合成 baseline（human/episode_len/fixed_*）的 series 是斜坡/常数，全部误判成 step 0
修正: 直接使用 records 里流水线给出的 tau_step（fired=True 时）；未 fired 记 miss
另加两个解析参考:
  ref_earliestS : 最早 S（若无 S 用最早 N）—— "理想的人工时刻"
  ref_firstN    : 最早 N（若无 N 用最早 S）—— "理想的必然失败点"
"""
import json, collections, statistics, sys
sys.path.insert(0, '/media/star/Work/Sim/timing_value_rd')
from interval_eval_decay import score_episode_decay as score_episode
from interval_eval import fpr_good_region, aggregate, TIER_WEIGHT

ANN = json.load(open('annotations_v3_FINAL.json'))
def to_rid(k):
    t, s, l = k.split('/')
    return f"{t}/s{int(s.replace('selector',''))}/l{int(l.replace('layout',''))}"
MOM = {to_rid(k): (v.get('moments') or [], v.get('L') or 0) for k, v in ANN.items()}
SIDX = {}
for line in open('/tmp/rep_series_v3/series_index.jsonl'):
    d = json.loads(line); SIDX[d['rollout_id']] = d

REC = collections.defaultdict(dict)
for line in open('/tmp/rep_series_v3/records.jsonl'):
    r = json.loads(line); REC[r['method']][r['rollout_id']] = r

def score_one(rid, tau):
    mom, L = MOM[rid]
    res = score_episode(mom, L, tau)
    res['rollout_id'] = rid; res['tau'] = tau
    return res

def eval_method(method):
    rows = []
    for rid, r in REC[method].items():
        if rid not in MOM: continue
        fired = bool(r.get('fired')); tau = r.get('tau_step')
        tau = tau if (fired and tau is not None) else None
        res = score_one(rid, tau)
        # FPR_G 用 taus（候选 crossings）
        ex = r.get('extra') or {}
        taus = r.get('taus') or []
        res['fpr_g'] = fpr_good_region(taus, MOM[rid][0])
        rows.append(res)
    return aggregate(rows), rows

def eval_ref(name, pick):
    rows = []
    for rid, (mom, L) in MOM.items():
        ms = [m for m in mom if isinstance(m.get('t'), (int, float))]
        Ss = sorted(m['t'] for m in ms if m.get('tier') == 'S')
        Ns = sorted(m['t'] for m in ms if m.get('tier') == 'N')
        tau = pick(Ss, Ns)
        rows.append(score_one(rid, tau))
    return aggregate(rows), rows

def main():
    methods = sorted(REC.keys())
    print('%-22s %6s %7s %7s  %s' % ('method', 'n评', 'mean', 'FPR_G', '档位分布'))
    print('-'*104)
    allout = {}
    for m in methods + ['__ref_earliestS', '__ref_firstN']:
        if m.startswith('__ref'):
            pick = (lambda S, N: (S[0] if S else (N[0] if N else None))) if 'earliestS' in m \
                   else (lambda S, N: (N[0] if N else (S[0] if S else None)))
            agg, rows = eval_ref(m, pick)
        else:
            agg, rows = eval_method(m)
        allout[m] = {'agg': agg, 'rows': rows}
        tg = agg['tiers']
        key = ('A','B','C','E','D','miss','nolabel','noseries')
        tg_s = ' '.join(f'{k}:{tg[k]}' for k in key if tg.get(k))
        ms = agg['mean_score']; fp = agg['mean_fpr_g']
        print('%-22s %6d %7s %7s  %s' % (
            m.replace('__ref_','REF:'), agg['n_labeled'],
            f'{ms:.3f}' if ms is not None else '-',
            f'{fp:.3f}' if fp is not None else '-', tg_s))
    json.dump({m: allout[m]['agg'] for m in allout}, open('/tmp/e2_v3_summary.json','w'), ensure_ascii=False, indent=1)
    with open('/tmp/e2_v3_rows.jsonl','w') as f:
        for m in allout:
            for r in allout[m]['rows']:
                r2 = dict(r); r2['method'] = m
                f.write(json.dumps(r2, ensure_ascii=False)+'\n')
    print('\n写出 /tmp/e2_v3_summary.json + /tmp/e2_v3_rows.jsonl')

if __name__ == '__main__':
    main()
