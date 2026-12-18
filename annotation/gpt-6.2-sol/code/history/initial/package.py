import csv
import json
from collections import Counter
from pathlib import Path

from full import ROOT,TMP,TASKS,OLD,VIEWS,read,id_for

DST = ROOT/'annotation_ab_r1_r2'
OLD_DIR = OLD.parent

def load_overrides():
    overrides={}
    for row in (TMP/'reviewed.tsv').read_text().splitlines():
        ident,st,note=row.split('\t')
        assert ident not in overrides,ident
        points=[]
        if st!='-':
            for token in st.split(','):
                a,*b=map(int,token.split(':'))
                points.append({'a':a, 'b':b[0]} if b else {'a':a})
        overrides[ident]=dict(events=points,notes=note,evidence=[],status='labeled',method='video_frame_review_full_batch')
    return overrides

def save(name,content):
    target=DST/name
    staged=target.with_suffix(target.suffix+'.tmp')
    staged.write_text(content)
    staged.replace(target)

def validate(e):
    event_list=e['events']
    assert e['fps']==25 and e['frames']>0
    assert isinstance(e['success'],bool)
    assert all((ROOT/p).is_file() for p in e['videos'].values())
    assert set(e['videos'])==set(VIEWS)
    assert all(sorted(p.keys()) in (['a'],['a','b']) for p in event_list)
    assert all(isinstance(p['a'],int) and 0<=p['a']<e['frames'] for p in event_list)
    assert all(isinstance(p['b'],int) and p['a']<p['b']<e['frames'] for p in event_list if 'b' in p)
    assert all(a['a']<b['a'] for a,b in zip(event_list,event_list[1:]))
    assert len(e['evidence'])==len(event_list) if e['method']=='state_video_prescreen' else not e['evidence']
    for event,ev in zip(event_list,e['evidence']):
        assert (event['a'],event.get('b'))==(ev['a'],ev['b'])

def build():
    eps=[json.loads(line) for line in (TMP/'batch.jsonl').open()]
    old={e['id']:e for e in read(OLD)['episodes']}
    overrides=load_overrides()
    raw_paths=list(ROOT.glob('data/farm_clean_r*/*/selector*/layout*/episode.json'))
    assert len(eps)==len(raw_paths)==len({x['id'] for x in eps})==2040
    assert {e['id'] for e in eps}=={id_for(path) for path in raw_paths}
    assert set(overrides).isdisjoint(old)
    assert set(overrides)<={e['id'] for e in eps}
    count=Counter(e['round'] for e in eps)
    assert count=={1:1020,2:1020}
    direct=[]
    for ep in sorted(eps,key=lambda e:(e['round'],e['task'],e['selector'],e['layout'])):
        if ep['id'] in old:
            before=old[ep['id']]
            assert all(ep[k]==before[k] for k in ('events','notes','method','frames','success'))
        if ep['id'] in overrides:ep.update(overrides[ep['id']])
        ep['notes']=ep['notes'].replace('；','。')
        validate(ep)
        f=('id','task','round','selector','layout','success','frames','status','method','notes','events')
        record={k:ep[k] for k in f}
        if ep['evidence']:record['evidence']=ep['evidence']
        direct.append(record)
    lookup={e['id']:e for e in eps}
    web_episodes=[lookup[e['id']] for e in direct]
    metadata={
        'rounds':['farm_clean_r1','farm_clean_r2'],
        'frame_index_base':0,
        'fps':25,
        'review_method':{
            'labeled':'已有或本次补做的视频抽帧标注。',
            'automatic':'任务物体状态生成的初标，读取原视频候选帧并检查画面变化，点位尚未逐条视觉复核。',
            'pending':'证据不确定或原始失败但未定位到可标点。含已定位的候选时保留其 a/b。',
        },
    }
    # A flat JSON follows the episode/event layout of the existing r1 sampler.
    save('event_points_ab_r1_r2.json',json.dumps({**metadata,'episodes':direct},ensure_ascii=False,indent=2)+'\n')
    payload=json.dumps({**metadata,'tasks':TASKS,'episodes':web_episodes},ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    page=(TMP/'review_template.html').read_text()
    assert page.count('__DATA__')==1
    save('event_video_review_r1_r2.html',page.replace('__DATA__',payload))
    guide=(OLD_DIR/'AB_ANNOTATION_GUIDE.md').read_text().replace('event_points_ab_r1.json','event_points_ab_r1_r2.json').replace('event_video_review_r1.html','event_video_review_r1_r2.html').replace('r1 每任务 50 条的点标注','r1 / r2 全量点标注')
    save('AB_ANNOTATION_GUIDE.md',guide)
    cols=['id','round','task','selector','layout','success','frames','status','point_count','a_frames','b_frames','head','left_wrist','right_wrist','notes']
    with (DST/'review_queue_r1_r2.tsv.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,cols,delimiter='\t',lineterminator='\n')
        w.writeheader()
        pending=[e for e in direct if e['status']=='pending']
        for e in sorted(pending,key=lambda e:(bool(e['events']),e['round'],e['task'],e['selector'],e['layout'])):
            w.writerow({**{k:e[k] for k in cols if k in e},**lookup[e['id']]['videos'],
                'point_count':len(e['events']),'a_frames':','.join(str(p['a']) for p in e['events']),
                'b_frames':','.join(str(p.get('b','')) for p in e['events'])})
    (DST/'review_queue_r1_r2.tsv.tmp').replace(DST/'review_queue_r1_r2.tsv')
    totals=Counter(e['status'] for e in direct)
    n_a=sum(len(e['events']) for e in direct)
    n_b=sum('b' in p for e in direct for p in e['events'])
    report=[
        '# RoboDojo r1 / r2 问题事件点标注','',
        f"覆盖两轮全部 {len(direct):,} 条自主轨迹，r1 和 r2 各 1,020 条。原有的 {len(old)} 条点位保留，本轮新增 {len(direct)-len(old):,} 条首轮记录。", '',
        '| 任务 | r1 | r2 | 含事件的轨迹 | a | b | 优先复核 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for t,description in TASKS.items():
        group=[e for e in direct if e['task']==t]
        pts=[p for e in group for p in e['events']]
        report.append(f"| {description['name']} | {sum(e['round']==1 for e in group)} | {sum(e['round']==2 for e in group)} | {sum(bool(e['events']) for e in group)} | {len(pts)} | {sum('b' in p for p in pts)} | {sum(e['status']=='pending' for e in group)} |")
    report.append(f"| 合计 | 1020 | 1020 | {sum(bool(e['events']) for e in direct)} | {n_a} | {n_b} | {totals['pending']} |")
    report.extend([
        '',
        '## 复核状态','',
        f"- `labeled` {totals['labeled']} 条。包含已交付的 {len(old)} 条和本轮针对候选及疑难点新做的视频抽帧标注 {len(overrides)} 条。",
        f"- `automatic` {totals['automatic']} 条。根据物体位置、朝向和任务进展生成首轮点位，读取原视频候选附近的画面以检查变化。该检查没有逐条验证画面中事件的语义。",
        f"- `pending` {totals['pending']} 条。其中 {sum(not e['events'] for e in pending)} 条尚未定位到点，其余条目带有需优先核对的初标。",
        '',
        '每个事件仅包含 `a` 和可选的 `b`。使用原视频从 0 开始的 25 fps 帧号。自动初标的控制步按轨迹长度映射到视频，其帧边界可偏移数帧。即使 `events` 为空，轨迹的原始成功或失败结果仍保留。自动筛查尤其可能漏掉遮挡下的抓空、短时偏离和未造成明显物体变化的受阻。','',
        '`evidence` 是自动点位的来源记录。其 `confidence` 表示物体状态阈值和候选附近画面变化的强度。RoboDojo 分数和 FLORA 仅在复核页中提示回看位置。','',
        'r1 倒液 selector2/layout31 的原始状态文件无法通过 CRC 校验，该轨迹已直接从三机位录像定位。','',
        '## 文件','',
        '- [全量点标注 JSON](event_points_ab_r1_r2.json)',
        '- [三机位视频复核页](event_video_review_r1_r2.html)',
        '- [优先复核清单](review_queue_r1_r2.tsv)',
        '- [A/B 标注标准](AB_ANNOTATION_GUIDE.md)','',
        '从项目交付目录打开复核页以读取原视频。可按轮次、任务及复核状态筛选，点击进度条下的点位跳转到相应原视频帧。页面可编辑点位并导出全量 JSON。','',
    ])
    save('README.md','\n'.join(report))
    print('\n'.join(report[:19]))
    print(totals)

if __name__=='__main__':
    build()
