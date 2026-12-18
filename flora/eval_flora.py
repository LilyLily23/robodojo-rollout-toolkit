#!/usr/bin/env python3
"""按用户 2026-11-02 21:20 的协议评估 FLORA dense reward
   FLORA 的 1(failure) / 2(suboptimal) 都当 **S**
   指标: A 最小距离 / B 段落包含 / C 提前量 / D 成功失败差异
"""
import json, sys, statistics, collections

ANN = json.load(open('/media/star/Work/Sim/timing_value_rd/annotations_v3_FINAL.json'))
def to_rid(k):
    t, s, l = k.split('/')
    return f"{t}_s{int(s.replace('selector',''))}_l{int(l.replace('layout',''))}"
DATA = {to_rid(k): v for k, v in ANN.items()}

def segments_from_frame_scores(fs, L, min_len=3):
    """把逐帧 1/2/3 → 连续 S 段 [(start_step, end_step)]（1 和 2 都算 S）"""
    n = len(fs)
    if n == 0: return []
    segs = []; cur = None
    for i, v in enumerate(fs):
        isS = (v in (1, 2))
        if isS and cur is None: cur = i
        elif not isS and cur is not None:
            segs.append((cur, i-1)); cur = None
    if cur is not None: segs.append((cur, n-1))
    # 映射帧→步（帧数≈步数+1）
    scale = L / max(1, n)
    out = [((int(a*scale), int(b*scale))) for a, b in segs if (b-a+1) >= min_len]
    return out

def evaluate(rows):
    res = []
    for r in rows:
        rid = r.get('id')
        if rid not in DATA: continue
        ann = DATA[rid]; L = ann.get('L') or 0
        mom = [m for m in (ann.get('moments') or []) if isinstance(m.get('t'), (int,float))]
        Ss = sorted(m['t'] for m in mom if m.get('tier') == 'S')
        Ns = sorted(m['t'] for m in mom if m.get('tier') == 'N')
        marks = sorted(Ss + Ns)
        fs = r.get('frame_scores') or []
        segs = segments_from_frame_scores(fs, L) if fs else []
        starts = [a for a, b in segs]
        tau1 = starts[0] if starts else None
        d = {'id': rid, 'task': ann['task'], 'success': bool(ann.get('success')),
             'L': L, 'n_marks': len(marks), 'Ss': Ss, 'Ns': Ns,
             'tau_flora': tau1, 'n_segs': len(segs), 'segs': segs}
        # A: 每个段起点到最近标记的距离
        if starts and marks:
            d['dist_starts'] = [min(abs(s - m) for m in marks) for s in starts]
            d['dist_first'] = d['dist_starts'][0]
        # B: 包含关系
        if segs and marks:
            d['marks_covered'] = sum(1 for m in marks if any(a <= m <= b for a, b in segs)) / len(marks)
        if segs and marks:
            d['segs_with_mark'] = sum(1 for a, b in segs if any(a <= m <= b for m in marks)) / len(segs)
        if segs and Ss:
            d['firstS_in_first_seg'] = bool(segs[0][0] <= Ss[0] <= segs[0][1])
        # C: 提前量
        if tau1 is not None and Ss:
            d['delta_S'] = tau1 - Ss[0]
        if tau1 is not None and Ns:
            d['delta_N'] = tau1 - Ns[0]
        fs2 = fs or []
        d['s_frac'] = (sum(1 for v in fs2 if v in (1,2)) / len(fs2)) if fs2 else 0.0
        res.append(d)
    return res

def report(res):
    print('=== 总体 ===')
    print('  episodes:', len(res))
    fail = [r for r in res if not r['success']]
    succ = [r for r in res if r['success']]
    for name, grp in (('失败', fail), ('成功', succ)):
        fired = [r for r in grp if r['tau_flora'] is not None]
        print('  %s: %d 条 · FLORA 触发 %d (%.0f%%)' % (name, len(grp), len(fired), 100*len(fired)/max(1,len(grp))))
    print()
    print('=== A. 最小距离（失败 episode）===')
    ds = [x for r in fail for x in (r.get('dist_starts') or [])]
    d1 = [r['dist_first'] for r in fail if r.get('dist_first') is not None]
    for name, arr in (('所有段起点', ds), ('每条首段', d1)):
        if arr:
            q = statistics.quantiles(arr, n=10) if len(arr) >= 10 else None
            print('  %-12s n=%d 中位=%.0f 步 (%.1f%%L)  p90=%.0f' % (
                name, len(arr), statistics.median(arr),
                100*statistics.median(arr)/max(1,statistics.median([r['L'] for r in fail])),
                q[8] if q else 0))
    print()
    print('=== B. 包含关系（失败 episode）===')
    mc = [r['marks_covered'] for r in fail if 'marks_covered' in r]
    sc = [r['segs_with_mark'] for r in fail if 'segs_with_mark' in r]
    fb = [r['firstS_in_first_seg'] for r in fail if 'firstS_in_first_seg' in r]
    if mc: print('  人工标记被 FLORA 段覆盖: 均值 %.1f%%  中位 %.1f%%' % (100*statistics.mean(mc), 100*statistics.median(mc)))
    if sc: print('  FLORA 段含至少 1 个人工标记: 均值 %.1f%%' % (100*statistics.mean(sc)))
    if fb: print('  首个 S 落在第一个 FLORA 段内: %.1f%%' % (100*sum(fb)/len(fb)))
    print()
    print('=== C. 提前量（失败 episode，负=FLORA 更早）===')
    dS = [r['delta_S'] for r in fail if 'delta_S' in r]
    dN = [r['delta_N'] for r in fail if 'delta_N' in r]
    for name, arr, ref in (('Δ_S', dS, 'S'), ('Δ_N', dN, 'N')):
        if arr:
            q = statistics.quantiles(arr, n=10) if len(arr) >= 10 else None
            print('  %s: n=%d 中位=%.0f 步  p10=%.0f  p90=%.0f  |  **≤0 的比例 %.1f%%**' % (
                name, len(arr), statistics.median(arr), q[0] if q else arr[0], q[8] if q else arr[-1],
                100*sum(1 for x in arr if x <= 0)/len(arr)))
    print()
    print('=== D. 成功 episode 的假阳性 ===')
    sf = [r for r in succ if r['tau_flora'] is not None]
    print('  触发率: %.1f%% (%d/%d)' % (100*len(sf)/max(1,len(succ)), len(sf), len(succ)))
    if succ:
        fracs = [r.get('s_frac') or 0.0 for r in succ]
        print('  平均 S 帧占比: %.1f%%  中位 %.1f%%' % (100*statistics.mean(fracs), 100*statistics.median(fracs)))
    print()
    print('=== E. 分任务（关键：FLORA 在哪些任务上 work）===')
    print('%-26s %5s %7s %9s %9s %9s %9s' % ('task','n','失败数','首段距中位','Δ_N≤0占比','标记覆盖','成功S帧%'))
    tasks = sorted(set(r['task'] for r in res))
    for t in tasks:
        g = [r for r in res if r['task'] == t]
        gf = [r for r in g if not r['success']]
        d1 = [r['dist_first'] for r in gf if r.get('dist_first') is not None]
        dn = [r['delta_N'] for r in gf if 'delta_N' in r]
        mc = [r['marks_covered'] for r in gf if 'marks_covered' in r]
        gs = [r for r in g if r['success']]
        sf = [r.get('s_frac') or 0 for r in gs]
        print('%-26s %5d %7d %9s %9s %9s %9s' % (
            t, len(g), len(gf),
            ('%.0f' % statistics.median(d1)) if d1 else '-',
            ('%.0f%%' % (100*sum(1 for x in dn if x<=0)/len(dn))) if dn else '-',
            ('%.0f%%' % (100*statistics.mean(mc))) if mc else '-',
            ('%.1f%%' % (100*statistics.mean(sf))) if sf else '-'))

if __name__ == '__main__':
    rows = []
    for p in sys.argv[1:]:
        for line in open(p):
            rows.append(json.loads(line))
    print('读入:', len(rows), '条')
    res = evaluate(rows)
    report(res)
    json.dump(res, open('/tmp/flora_eval_rows.json','w'), ensure_ascii=False, indent=1)
    print('\n明细 → /tmp/flora_eval_rows.json')
