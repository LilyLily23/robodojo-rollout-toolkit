import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from full import TMP, TASKS, np
from package import DST, HTML_FILE, JSON_FILE, QUEUE_FILE, RECORD_FIELDS, save, validate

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
FIRST_VISUAL = {'video_frame_review', 'video_frame_review_partial'}
NO_POINT_NOTE = '保留首轮候选帧，供对照视频复核。'

def read_lines(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def coverage(row):
    value = row['coverage']
    return 'head_overview' if value == 'head_overview_all' else value

def overview_frames(original):
    last = original['frames'] - 1
    task = original['task']
    if task == 'make_kong':
        if last >= 420:
            return [0,55,115,154,194,226,252,295,347,382,465,last]
        phases = [0,57,110,155,195,227,256,285,316,346,366,last]
        result = sorted({min(last, frame) for frame in phases})
        while len(result) < 12:
            a,b = max(zip(result,result[1:]),key=lambda pair:pair[1]-pair[0])
            result.append((a+b)//2)
            result.sort()
        return result
    assert task in ('build_tower','pour_liquid_into_cup','put_bottles_into_dustbin')
    regular = np.linspace(0,last,10,dtype=int).tolist()
    starts = [p['a'] for p in original['events']][:2]
    returns = [p['b'] for p in original['events'] if 'b' in p][:1]
    hints = ([p['frame'] for p in original['hints'] if p.get('source')=='subgoal_screen'][:1]
             if task != 'pour_liquid_into_cup' else [])
    return sorted(set(regular+starts+returns+hints))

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
    existing_visual = ep['method'] in FIRST_VISUAL
    if existing_visual and not row.get('supersedes_visual'):
        if row.get('notes') and row['notes'] != ep['notes']:
            new_review['notes'] = row['notes']
        return
    if proposed is not None:
        if row.get('additive_early') and existing_visual:
            anchor = proposed[0]['a']
            identical = next((p for p in ep['events'] if abs(p['a']-anchor) <= 30),None)
            later = [p for p in ep['events'] if p['a'] >= 290]
            if identical and 'b' in identical:
                proposed[0] = {**proposed[0], 'b':identical['b']}
            if later or (identical and ep['status']=='labeled'):
                proposed = [*proposed, *later]
                row = {**row, 'notes': row['notes'].removesuffix('后续抓放另行判断。') + ' 另一次复核记录。' + ep['notes']}
            if identical and ep['status']=='labeled':
                status = 'labeled'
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
    raw_stage = {e['id']:e for e in read_lines(TMP/'stages.jsonl')}
    for ident,(source,row) in reviewed.items():
        if source in ('tower','pour','mahjong','bottles'):
            row = {**row, 'head_frames': overview_frames(raw_stage[ident])}
        update_episode(episodes[ident],row,source)
    for ident,row in root.items():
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

    pending = [e for e in episodes.values() if e['status']=='pending']
    media_issue = episodes['round-04_put_bottles_into_dustbin_s2_l29']
    weak_media = '近乎全白' in media_issue.get('frame_review', {}).get('notes', '')
    queue_tmp = DST/(QUEUE_FILE+'.tmp')
    with queue_tmp.open('w',newline='',encoding='utf-8') as f:
        cols = ['id','round','task','selector','layout','success','method','a_frames','b_frames',
                'subgoal_hint_frames','head','left_wrist','right_wrist','notes','frame_review','visual_review_notes']
        writer = csv.DictWriter(f,cols,delimiter='\t',lineterminator='\n')
        writer.writeheader()
        for e in sorted(pending,key=lambda e:(not any(h.get('source')=='subgoal_screen' for h in e['hints']),
                                              bool(e['events']),e['round'],e['task'],e['selector'],e['layout'])):
            writer.writerow({**{k:e[k] for k in cols if k in e and k!='frame_review'}, **e['videos'],
                'a_frames': ','.join(str(p['a']) for p in e['events']),
                'b_frames': ','.join(str(p.get('b','')) for p in e['events']),
                'subgoal_hint_frames': ','.join(str(h['frame']) for h in e['hints'] if h.get('source')=='subgoal_screen'),
                'frame_review': e.get('frame_review',{}).get('coverage',''),
                'visual_review_notes': e.get('frame_review',{}).get('notes','')})

    counts = Counter(e['status'] for e in episodes.values())
    head_frames = sum(len(e.get('frame_review',{}).get('head_frames',[])) for e in episodes.values())
    new_review = sum(e['events'] != before['events'] for e,before in
                     zip(episodes.values(),json.loads((BASE/JSON_FILE).read_text())['episodes'],strict=True))
    report = [
        '# RoboDojo round-03 / round-04 问题事件标注', '',
        f'本轮全量视觉抽帧覆盖 {len(reviewed):,} / {len(episodes):,} 条轨迹。两轮各 1,020 条。',
        f'汇总中共有 {covered:,} 条带画面复核记录，共查看 {head_frames:,} 帧头部全程抽帧，其中 {dense:,} 条含三机位加密抽帧。本轮调整 {new_review:,} 条轨迹的事件点位。', '',
        '| 任务 | round-03 已查看 | round-04 已查看 | 三机位加密 | 已给出视频结论 | 优先复核 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for task,spec in TASKS.items():
        group = [e for e in episodes.values() if e['task']==task]
        metrics = [sum(e['round']==r and e['id'] in reviewed for e in group) for r in (3,4)]
        metrics.extend([sum(e.get('frame_review',{}).get('coverage')=='three_view_dense' for e in group),
                        sum(e['status']=='labeled' for e in group),sum(e['status']=='pending' for e in group)])
        report.append(f"| {spec['name']} | "+" | ".join(map(str,metrics))+" |")
    if weak_media:
        report += ['', '投瓶 `round-04_put_bottles_into_dustbin_s2_l29` 的三机位画面近乎全白，已检查画面，点位仍待复核。']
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
    save(JSON_FILE,json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    save(HTML_FILE,html)
    queue_tmp.replace(DST/QUEUE_FILE)
    save('README.md','\n'.join(report))
    print('coverage',covered,'dense',dense,'changed',new_review, 'states',counts)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--allow-partial',action='store_true')
    build(parser.parse_args().allow_partial)
