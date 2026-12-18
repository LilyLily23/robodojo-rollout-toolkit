#!/usr/bin/env python3
"""生成 FLORA 时间轴可视化 HTML（每任务 3 成功 + 7 失败）"""
import json, os, statistics, random

ROOT = '/media/star/Work/Sim/timing_value_rd'
ann = json.load(open(f'{ROOT}/annotations_v3_FINAL.json'))
def to_rid(k):
    t,s,l = k.split('/'); return f"{t}_s{int(s.replace('selector',''))}_l{int(l.replace('layout',''))}"
DATA = {to_rid(k): (dict(v, key=k)) for k, v in ann.items()}
ROWS = {r['id']: r for r in (json.loads(l) for l in open('/tmp/flora_240.jsonl'))}

def medfilt(x,k=25):
    n=len(x)
    if n==0: return []
    h=k//2
    return [int(statistics.median(x[max(0,i-h):min(n,i+h+1)])) for i in range(n)]

TASKS = {
 'fold_clothes': '叠衣服', 'pour_liquid_into_cup': '倒液体',
 'stack_bowls': '叠碗', 'put_bottles_into_dustbin': '扔瓶子',
 'make_kong': '麻将杠', 'build_tower': '搭塔',
}
random.seed(7)
sel = []
for task in TASKS:
    cands = [k for k,v in DATA.items() if v['task']==task and k in ROWS]
    succ = [k for k in cands if DATA[k].get('success')]
    fail = [k for k in cands if not DATA[k].get('success')]
    # 优先选有人工标注的
    fail_s = sorted(fail, key=lambda k: -len(DATA[k].get('moments') or []))
    succ_s = sorted(succ, key=lambda k: -len(DATA[k].get('moments') or []))
    pick = fail_s[:7] + succ_s[:3]
    sel += pick

out = []
for k in sel:
    v = DATA[k]; r = ROWS[k]
    L = v.get('L') or 0
    fs = r.get('frame_scores') or []
    fs_f = medfilt(fs, 25)
    n = len(fs_f) or 1
    scale = L / n
    # 压缩成 run-length（滤波后）
    runs = []
    if fs_f:
        cur = fs_f[0]; start = 0
        for i in range(1, n):
            if fs_f[i] != cur:
                runs.append([int(start*scale), int(i*scale), cur]); cur = fs_f[i]; start = i
        runs.append([int(start*scale), int(n*scale), cur])
    moments = [m for m in (v.get('moments') or []) if isinstance(m.get('t'), (int,float))]
    # rationales
    rats = []
    for s in (r.get('segments') or []):
        if s.get('rationale'):
            fps = r.get('fps') or 25
            rats.append([int(s['start_s']*fps), int(s['end_s']*fps), s.get('score'), s['rationale']])
    clips = [round(c['start_s']*(r.get('fps') or 25)) for c in (r.get('clips') or [])]
    out.append({
        'id': k, 'task': v['task'], 'task_zh': TASKS[v['task']],
        'success': bool(v.get('success')), 'L': L,
        'dur': r.get('duration_s'),
        'runs': runs, 'moments': [{'t': m['t'], 'tier': m.get('tier')} for m in moments],
        'rats': rats, 'clips': clips,
        'frac': r.get('fraction'),
        'video': f"annotation_v2/media3/{v['task']}/selector{v['key'].split('/')[1].replace('selector','')}/layout{v['key'].split('/')[2].replace('layout','')}_head.mp4",
    })

print('选中 episodes:', len(out), '| 失败', sum(1 for e in out if not e['success']), '| 成功', sum(1 for e in out if e['success']))
json.dump(out, open('/tmp/flora_viz.json','w'), ensure_ascii=False)
print('数据 → /tmp/flora_viz.json', os.path.getsize('/tmp/flora_viz.json'), 'bytes')
