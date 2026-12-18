import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from full import ROOT, TMP, TASKS, VIEWS

DST = ROOT/'annotation_ab_r1_r2'
HTML_FILE = 'event_video_review_r1_r2.html'
JSON_FILE = 'event_points_ab_r1_r2.json'
QUEUE_FILE = 'review_queue_r1_r2.tsv'
RECORD_FIELDS = ('id','task','round','selector','layout','success','frames','status','method','notes','events')

def save(name,value):
    target = DST/name
    temp = target.with_suffix(target.suffix+'.tmp')
    temp.write_text(value,encoding='utf-8')
    temp.replace(target)

def validate(ep):
    ident = ep['id']
    n = ep['frames']
    assert ep['fps']==25 and n>0 and isinstance(ep['success'],bool)
    assert set(ep['videos'])==set(VIEWS)
    assert all(rel.startswith(f"data/farm_clean_r{ep['round']}/") and (ROOT/rel).is_file()
               for rel in ep['videos'].values()), ident
    starts=[p['a'] for p in ep['events']]
    assert starts==sorted(set(starts)),ident
    for p in ep['events']:
        assert set(p) in ({'a'},{'a','b'}) and all(type(v) is int for v in p.values()), (ident,p)
        assert 0<=p['a']<n and ('b' not in p or p['a']<p['b']<n), (ident,p)
    if ep['method']=='state_video_prescreen':
        assert [(x['a'],x.get('b')) for x in ep['events']]==[(x['a'],x.get('b')) for x in ep['evidence']],ident
    assert all(0<=h['frame']<n for h in ep['hints']),ident



SOURCES = {
    'tower': 'build_tower',
    'fold': 'fold_clothes',
    'mahjong': 'make_kong',
    'pour': 'pour_liquid_into_cup',
    'bottles': 'put_bottles_into_dustbin',
    'bowls': 'stack_bowls',
}
COVERAGES = {'head_overview': 1, 'three_view_dense': 2}
BASE = TMP/'before_full_visual'
FIRST_VISUAL = {'video_frame_review', 'video_frame_review_partial', 'video_frame_review_full_batch', 'pilot_reused'}
NO_POINT_NOTE = '保留首轮候选帧，供对照视频复核。'

def read_lines(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def coverage(row):
    value = row['coverage']
    return 'head_overview' if value == 'head_overview_all' else value

def update_episode(ep, row, source):
    old_review = ep.get('frame_review', {})
    new_review = dict(old_review)
    new_review['coverage'] = max(old_review.get('coverage', 'head_overview'),
                                 coverage(row), key=COVERAGES.get)
    note = row.get('review_notes') or row.get('observation') or row.get('overview_observation') or row.get('finding')
    if isinstance(note, str) and note:
        new_review['notes'] = note
    frames = (row.get('head_frames') or row.get('viewed_frames')
              or row.get('overview_frames') or row.get('review_head_frames'))
    if isinstance(frames, list) and all(type(p) is int for p in frames):
        assert frames == sorted(set(frames)) and all(0 <= p < ep['frames'] for p in frames), ep['id']
        assert frames[0]==0 and frames[-1]==ep['frames']-1, ep['id']
        new_review['head_frames'] = frames
    centers = row.get('dense_centers')
    if isinstance(centers, list) and all(type(p) is int and 0 <= p < ep['frames'] for p in centers):
        new_review['dense_centers'] = sorted(set(centers))
    ep['frame_review'] = new_review

    proposed = row.get('events')
    if proposed is not None:
        assert all(set(p) in ({'a'}, {'a','b'}) and all(type(v) is int for v in p.values())
                   for p in proposed), (source, ep['id'], proposed)
    status = row.get('status')
    assert status in (None, 'pending', 'labeled'), row
    existing_visual = ep['method'] in FIRST_VISUAL or any(x.get('source')=='video_frame_review' for x in ep['evidence'])
    if existing_visual and not row.get('supersedes_visual'):
        if row.get('notes') and row['notes'] != ep['notes']:
            new_review['notes'] = row['notes']
        return
    if proposed is not None:
        if status != 'labeled':
            lost = [p for p in ep['events'] if p not in proposed
                    and not any(abs(q['a']-p['a']) <= 8 for q in proposed)]
            for hint in lost:
                ep['hints'].append(dict(frame=hint['a'], reason=NO_POINT_NOTE, source='previous_candidate'))
        ep['events'] = proposed
        ep['evidence'] = []
        ep['method'] = 'video_frame_review' if status == 'labeled' else 'video_frame_review_partial'
        ep['status'] = status or 'pending'
    elif status == 'labeled':
        ep['evidence'] = []
        ep['method'] = 'video_frame_review'
        ep['status'] = status
    elif status:
        ep['status'] = status
    point_note = row.get('notes') or row.get('review_notes')
    if point_note:
        if proposed is not None or status == 'labeled':
            ep['notes'] = point_note
        else:
            new_review['notes'] = point_note
    validate(ep)

def load_rows(episodes):
    reviewed = {}
    tasks = {}
    for source, task in SOURCES.items():
        filename = TMP/f'visual_{source}.jsonl'
        if not filename.exists():
            continue
        items = list(read_lines(filename))
        tasks[task] = len(items)
        for row in items:
            ident = row['id']
            assert ident in episodes and episodes[ident]['task'] == task, (task,ident)
            assert ident not in reviewed and coverage(row) in COVERAGES, row
            reviewed[ident] = source,row
    return reviewed,tasks

def build(allow_partial=False):
    html = (BASE/HTML_FILE).read_text(encoding='utf-8')
    marker = r'(<script id="dataset" type="application/json">)(.*?)(</script>)'
    payload = json.loads(re.search(marker,html,flags=re.S).group(2))
    episodes = {e['id']: e for e in payload['episodes']}
    reviewed,tasks = load_rows(episodes)
    print('visually viewed',len(reviewed),'/',len(episodes),tasks,flush=True)
    if not allow_partial:
        assert set(reviewed) == set(episodes), sorted(set(episodes)-set(reviewed))[:10]
    targeted = TMP/'visual_root.jsonl'
    if targeted.exists():
        root = {row['id']:row for row in read_lines(targeted)}
    else:
        root = {}
    protected_ids = {e['id'] for e in payload['episodes'] if e['method'] in FIRST_VISUAL
                     or any(h.get('source')=='video_frame_review' for h in e['evidence'])}
    for ident,(source,row) in reviewed.items():
        assert len(row.get('head_frames', [])) >= 9, (source,ident,row)
        update_episode(episodes[ident],row,source)
    for ident,row in root.items():
        if ident not in protected_ids and 'events' in row:
            ep = episodes[ident]
            if ep['method'] in FIRST_VISUAL:
                known=ep['events']
                extra=[p for p in row['events'] if not any(abs(q['a']-p['a']) <= 12 for q in known)]
                if extra:
                    row={**row,'events':sorted([*known,*extra],key=lambda p:p['a']),
                         'notes':ep['notes']+' 另一次加密复核。'+row['notes'], 'supersedes_visual':True}
                else:
                    row={**row, 'review_notes':row['notes']}
                    del row['events']
                    del row['status']
        update_episode(episodes[ident],row,'targeted cross-check')
    for ep in episodes.values():
        validate(ep)
    covered = sum('frame_review' in e for e in episodes.values())
    if not allow_partial:
        assert all(len(e['frame_review']['head_frames']) >= 9 for e in episodes.values())
    dense = sum(e.get('frame_review',{}).get('coverage')=='three_view_dense' for e in episodes.values())

    payload['review_method'] = {
        'labeled': '视频抽帧后给出事件结论。',
        'automatic': '已查看视频抽帧，保留自动候选，事件边界尚未逐点确认。',
        'pending': '优先加查。可能含已局部确认的点位，或尚未能定位点位。',
    }
    rows = []
    for ep in episodes.values():
        row = {k:ep[k] for k in RECORD_FIELDS}
        for k in ('evidence','frame_review'):
            if ep.get(k):
                row[k] = ep[k]
        rows.append(row)
    data = {k:payload[k] for k in ('rounds','frame_index_base','fps','review_method')}
    data['episodes'] = rows

    json_text = json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    html = re.sub(marker,lambda m:m[1]+json_text+m[3],html,flags=re.S,count=1)
    html = html.replace('<span id="state" class="status"></span>', '<span id="state" class="status"></span><span id="coverage" class="status" hidden></span>')
    html = html.replace('<small id="instruction" class="instruction"></small>',
                        '<small id="instruction" class="instruction"></small><small id="visual-notes" class="instruction" hidden></small>')
    html = html.replace('<option value="automatic">自动初标</option>', '<option value="automatic">保留初标</option>')
    html = html.replace('<option value="labeled">视频抽帧复核</option>', '<option value="labeled">已给出视频结论</option>')
    html = html.replace("labeled: '视频抽帧复核', pending: '优先复核', automatic: '自动初标'",
                        "labeled: '已给出视频结论', pending: '优先复核', automatic: '保留初标'")
    html = html.replace("  const pending = data.episodes.filter",
                        "  const viewed = data.episodes.filter(item => item.frame_review).length;\n  const pending = data.episodes.filter")
    html = html.replace(" + ' 条 · 视频抽帧复核 ' + done", " + ' 条 · 已查看画面 ' + viewed + ' · 已给出视频结论 ' + done")
    html = html.replace("  $('notes').value = state.notes || '';",
                        """  const review = item?.frame_review;
  $('coverage').hidden = !review;
  $('coverage').textContent = review?.coverage === 'three_view_dense' ? '三机位加密抽帧' : '全程头部抽帧';
  $('visual-notes').hidden = !review?.notes;
  $('visual-notes').textContent = review?.notes || '';
  $('notes').value = state.notes || '';""")

    html = html.replace("    if (!local[id] && item.evidence?.length)",
                        "    if (item.frame_review) record.frame_review=item.frame_review;\n    if (!local[id] && item.evidence?.length)")
    pending = [e for e in episodes.values() if e['status']=='pending']
    queue_tmp = DST/(QUEUE_FILE+'.tmp')
    with queue_tmp.open('w',newline='',encoding='utf-8') as f:
        cols = ['id','round','task','selector','layout','success','frames','status','point_count',
                'a_frames','b_frames','head','left_wrist','right_wrist','notes',
                'method','subgoal_hint_frames','frame_review','visual_review_notes']
        writer = csv.DictWriter(f,cols,delimiter='\t',lineterminator='\n')
        writer.writeheader()
        for e in sorted(pending,key=lambda e:(not any('牌组' in h['reason'] and '状态记录' in h['reason'] for h in e['hints']),
                                              bool(e['events']),e['round'],e['task'],e['selector'],e['layout'])):
            writer.writerow({**{k:e[k] for k in cols if k in e and k!='frame_review'}, **e['videos'],
                'point_count': len(e['events']),
                'a_frames': ','.join(str(p['a']) for p in e['events']),
                'b_frames': ','.join(str(p.get('b','')) for p in e['events']),
                'subgoal_hint_frames': ','.join(str(h['frame']) for h in e['hints'] if '牌组' in h['reason'] and '状态记录' in h['reason']),
                'frame_review': e.get('frame_review',{}).get('coverage',''),
                'visual_review_notes': e.get('frame_review',{}).get('notes','')})

    counts = Counter(e['status'] for e in episodes.values())
    head_frames = sum(len(e.get('frame_review',{}).get('head_frames',[])) for e in episodes.values())
    new_review = sum(e['events'] != before['events'] for e,before in
                     zip(episodes.values(),json.loads((BASE/JSON_FILE).read_text())['episodes'],strict=True))
    report = [
        '# RoboDojo r1 / r2 问题事件标注', '',
        f'本轮全量视觉抽帧覆盖 {len(reviewed):,} / {len(episodes):,} 条轨迹。两轮各 1,020 条。',
        f'汇总中共有 {covered:,} 条带画面复核记录，共查看 {head_frames:,} 帧头部全程抽帧，其中 {dense:,} 条含三机位加密抽帧。本轮调整 {new_review:,} 条轨迹的事件点位。', '',
        '| 任务 | r1 已查看 | r2 已查看 | 三机位加密 | 已给出视频结论 | 优先复核 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for task,spec in TASKS.items():
        group = [e for e in episodes.values() if e['task']==task]
        metrics = [sum(e['round']==r and e['id'] in reviewed for e in group) for r in (1,2)]
        metrics.extend([sum(e.get('frame_review',{}).get('coverage')=='three_view_dense' for e in group),
                        sum(e['status']=='labeled' for e in group),sum(e['status']=='pending' for e in group)])
        report.append(f"| {spec['name']} | "+" | ".join(map(str,metrics))+" |")
    report += [
        '', '每条使用覆盖轨迹起始、操作过程和片尾的多个头部视频帧。按任务补看关键动作、候选点、释放与后续结果。三机位加密复核覆盖部分边界、遮挡和同一子目标的恢复判定。',
        'A 为最早可见征兆。B 只在同一个子目标重新取得持续进展时填写。帧号从 0 开始，原视频为 25 fps。', '',
        f"- `labeled` {counts['labeled']:,} 条，已给出视频结论。",
        f"- `automatic` {counts['automatic']:,} 条，保留初标，逐点边界仍未确认。",
        f"- `pending` {counts['pending']:,} 条，优先看疑点，含 {sum(not e['events'] for e in pending):,} 条尚无点位。",
        '', 'JSON 的 `frame_review.coverage` 记录抽帧范围，`frame_review.head_frames` 保存逐条查看的头部帧号。自动候选与点位结论由 `status` 和 `method` 记录。', '',
        f'- [三机位视频复核页]({HTML_FILE})',
        f'- [全量 A/B 点位 JSON]({JSON_FILE})',
        f'- [优先复核清单]({QUEUE_FILE})',
        '- [A/B 标注标准](AB_ANNOTATION_GUIDE.md)', '',
    ]
    original=json.loads((BASE/JSON_FILE).read_text())['episodes']
    protected=[e for e in original if e['method'] in FIRST_VISUAL or
               any(x.get('source')=='video_frame_review' for x in e.get('evidence',[]))]
    for e in protected:
        assert e['events'] == episodes[e['id']]['events'], e['id']
    report[4:4] = [f'此前经视频确认的 {len(protected):,} 条记录保留原点位。']
    unreadable = [e for e in episodes.values() if e['status']=='pending'
                  and e['id'] in ('clean2_build_tower_s2_l22','clean2_make_kong_s0_l53')
                  and e.get('frame_review',{}).get('coverage')=='three_view_dense']
    for e in unreadable:
        note=e.get('frame_review',{}).get('notes') or e['notes']
        report.extend(['', f"`{e['id']}` · {note}"])
    assert len({e['id'] for e in original})==len(episodes)==2040
    assert [e['id'] for e in original]==list(episodes)
    save(JSON_FILE,json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    save(HTML_FILE,html)
    queue_tmp.replace(DST/QUEUE_FILE)
    save('README.md','\n'.join(report))
    print('coverage',covered,'dense',dense,'changed',new_review, 'states',counts)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--allow-partial',action='store_true')
    build(parser.parse_args().allow_partial)
