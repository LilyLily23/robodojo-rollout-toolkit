#!/usr/bin/env python3
"""从 FLORA campaign 打分里抽 E 点，按用户规则生成 arm4 cells

用户规则（2026-11-03）:
  ① 通用: E = 第一个"次优/失败"连续块的起点（1 秒中值滤波后）
  ② put_bottles: **只认失败块(1)**，次优不介入
  ③ make_kong: E < 10 步的 episode 排除
  ④ **0-20% 的 E 点在最终选择里占比 ≤ 45%**（其它位置优先）
  ⑤ 先用原样 E；恢复率低再试 E-20step

输出: cells 文件（selector / layout / t / traj.npz）+ 统计
"""
import json, statistics, collections, os, sys

ROOT='/media/star/Work/Sim/timing_value_rd'
TASKS=['fold_clothes','pour_liquid_into_cup','stack_bowls','put_bottles_into_dustbin','make_kong','build_tower']
TARGET=150        # 每任务 arm4 目标
EARLY_CAP=0.45    # 0-20% 的占比上限

def medfilt(x,k=25):
    n=len(x)
    if n==0: return []
    h=k//2
    return [int(statistics.median(x[max(0,i-h):min(n,i+h+1)])) for i in range(n)]

def blocks(series):
    out=[]
    if not series: return out
    cur=series[0]; st=0
    for i in range(1,len(series)):
        if series[i]!=cur:
            out.append((st,i-1,cur)); cur=series[i]; st=i
    out.append((st,len(series)-1,cur))
    return out

def E_of(row, task, min_block_frames=5):
    fs=row.get('frame_scores') or []
    if not fs: return None
    f=medfilt(fs,25)
    want=(1,) if task=='put_bottles_into_dustbin' else (1,2)
    for a,b,lab in blocks(f):
        if lab in want and (b-a+1)>=min_block_frames:
            return a, len(f)     # 帧索引 + 总帧数
    return None

# ---- 选格 QC（2026-11-03 lead 采纳）------------------------------------
# 机制化指标: 选中集 E/L 中位 vs 候选池 E/L 中位；Δ > QC_WARN 就告警。
# 只打印/落盘，不改变任何选格逻辑（规则仍由用户定）。
QC_WARN = 0.05


def qc_selection_shift(cand, sel, task):
    """返回 (pool_med, sel_med, delta)；数据不足返回 None."""
    import statistics
    pe = [c['E_frac'] for c in cand if c.get('E_frac') is not None]
    se = [c['E_frac'] for c in sel if c.get('E_frac') is not None]
    if not pe or not se:
        return None
    pm, sm = statistics.median(pe), statistics.median(se)
    return {'task': task, 'pool_n': len(pe), 'sel_n': len(se),
            'pool_median': round(pm, 4), 'sel_median': round(sm, 4),
            'delta': round(sm - pm, 4),
            'early_in_pool': sum(1 for x in pe if x < 0.20) / len(pe),
            'warn': (sm - pm) > QC_WARN}


def main(score_files, traj_map_file):
    rows=[]
    for p in score_files:
        if not os.path.exists(p): continue
        for line in open(p):
            try: rows.append(json.loads(line))
            except: pass
    TRAJ=json.load(open(traj_map_file))   # {"task_sX_lY": "/path/traj.npz"}

    per=collections.defaultdict(list)
    seen=set()
    for r in rows:
        rid=r.get('id')
        if not rid or rid in seen: continue
        seen.add(rid)
        if rid not in TRAJ: continue      # 只处理有 traj 的（= 有 medias 的失败 rollout）
        task=rid.split('_s')[0]
        # L = 视频帧数 - 1（原始视频 frames == steps+1）
        nf0=r.get('num_frames') or 0
        L=max(1, nf0-1)
        got=E_of(r, task)
        if not got: continue
        f0, nf = got
        scale = L/max(1,nf)
        E = int(f0*scale)
        if task=='make_kong' and E<10: continue
        parts=rid.split('_s'); sel=parts[1].split('_l')[0]; lay=parts[1].split('_l')[1]
        per[task].append({'id':rid,'task':task,'L':L,'E':E,'E_frac':E/max(1,L),
                          'traj':TRAJ.get(rid),'key':f"{task}/selector{sel}/layout{lay}"})

    out=collections.defaultdict(list)
    QC_ROWS=[]
    print('%-26s %6s %6s %8s %8s %10s' % ('task','候选','早期','选中','早期占比','补位策略'))
    for t in TASKS:
        cand=[c for c in per[t] if c['traj']]
        if not cand:
            print('%-26s %6d %6s %8s %8s %10s' % (t,0,'-','-','-','无数据')); continue
        early=[c for c in cand if c['E_frac']<0.20]
        later=[c for c in cand if c['E_frac']>=0.20]
        # 45% 上限决定最多能选多少:  later/(later+early) >= 0.55  →  total <= later/0.55
        max_total_by_cap = int(len(later)/max(1e-9,(1-EARLY_CAP))) if later else 0
        n_target = min(TARGET, len(cand), max_total_by_cap) if later else 0
        sel = later[:n_target]
        need = n_target - len(sel)
        # 补 early，且保证 early/total <= 45%
        max_early_ok = int((EARLY_CAP/(1-EARLY_CAP)) * len(sel)) if sel else 0
        take_early = max(0, min(need, len(early), max_early_ok))
        sel += early[:take_early]
        # 严格再校验一次
        while sel and (sum(1 for c in sel if c['E_frac']<0.20)/len(sel)) > EARLY_CAP:
            sel.pop()
        early_n=sum(1 for c in sel if c['E_frac']<0.20)
        out[t]=sel
        print('%-26s %6d %6d %8d %7.0f%% %10s' % (t, len(cand), len(early), len(sel),
              100*early_n/max(1,len(sel)), 'later优先' if len(later)>=n_target else 'early补位'))
        _qc = qc_selection_shift(cand, sel, t)
        if _qc is not None:
            QC_ROWS.append(_qc)

    # 写 cells
    lines=[]
    for t in TASKS:
        for c in out[t]:
            sel_=int(c['key'].split('/')[1].replace('selector',''))
            lay_=int(c['key'].split('/')[2].replace('layout',''))
            lines.append({'task':t,'selector':sel_,'layout':lay_,'t':round(c['E']/max(1,c['L']),4),
                          'E':c['E'],'L':c['L'],'traj':c['traj'],'id':c['id']})
    json.dump(lines, open('/tmp/E_cells_campaign.json','w'), ensure_ascii=False, indent=1)
    with open('/tmp/cells_E_campaign.tsv','w') as f:
        f.write('# task\tselector\tlayout\tt\tE_step\tL\ttraj.npz\n')
        for c in lines:
            f.write(f"{c['task']}\t{c['selector']}\t{c['layout']}\t{c['t']}\t{c['E']}\t{c['L']}\t{c['traj']}\n")
    print()
    print('总 cells:', len(lines))
    print('  → /tmp/E_cells_campaign.json + /tmp/cells_E_campaign.tsv')
    # ---- 选格 QC: 选中集 E/L 中位 vs 候选池中位 ----
    if QC_ROWS:
        print()
        print('=== 选格 QC（选中集 E/L 中位 vs 候选池中位，阈值 Δ>+%.2f 告警）===' % QC_WARN)
        for r in QC_ROWS:
            flag = 'WARN' if r['warn'] else 'OK  '
            print('[%s] %-26s pool n=%3d med=%.4f | sel n=%3d med=%.4f | Δ=%+.4f | 池早格占比 %.0f%%' % (
                flag, r['task'], r['pool_n'], r['pool_median'], r['sel_n'], r['sel_median'],
                r['delta'], 100 * r['early_in_pool']))
        bad = [r for r in QC_ROWS if r['warn']]
        if bad:
            print('[QC WARN] %d 个任务的选中集 E/L 中位比候选池晚 >%.2f —— 检查「later 优先」是否吃满配额'
                  % (len(bad), QC_WARN))
        json.dump(QC_ROWS, open('/tmp/E_cells_QC.json', 'w'), ensure_ascii=False, indent=1)
        print('  → /tmp/E_cells_QC.json')

if __name__=='__main__':
    main(sys.argv[1:-1], sys.argv[-1])
