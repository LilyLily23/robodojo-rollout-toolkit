import csv
import json
from collections import Counter
from pathlib import Path

from full import ROOT, TMP, TASKS, VIEWS, read, id_for

DST = ROOT / 'annotation_ab_round03_round04'
OLD = ROOT / 'annotation_ab_r1_r2'
STEM = 'round03_round04'
JSON_FILE = f'event_points_ab_{STEM}.json'
HTML_FILE = f'event_video_review_{STEM}.html'
QUEUE_FILE = f'review_queue_{STEM}.tsv'
RECORD_FIELDS = ('id', 'task', 'round', 'selector', 'layout', 'success', 'frames',
                 'status', 'method', 'notes', 'events')

def save(name, value):
    path = DST / name
    staged = path.with_suffix(path.suffix + '.tmp')
    staged.write_text(value, encoding='utf-8')
    staged.replace(path)

def points(value):
    if value == '-':
        return []
    output = []
    for token in value.split(','):
        a, *b = map(int, token.split(':'))
        output.append({'a': a, **({'b': b[0]} if b else {})})
    return output

def validate(episode):
    n = episode['frames']
    assert episode['fps'] == 25 and n > 0
    assert isinstance(episode['success'], bool)
    assert set(episode['videos']) == set(VIEWS)
    for path in episode['videos'].values():
        assert path.startswith(f"raw/round-{episode['round']:02}/")
        assert (ROOT/path).is_file(), path
    assert all(0 <= p['a'] < n and ('b' not in p or p['a'] < p['b'] < n)
               for p in episode['events'])
    starts = [p['a'] for p in episode['events']]
    assert starts == sorted(set(starts))
    if episode['method'] == 'state_video_prescreen':
        assert len(episode['events']) == len(episode['evidence'])
        for event, evidence in zip(episode['events'], episode['evidence']):
            assert (event['a'], event.get('b')) == (evidence['a'], evidence['b'])
    assert all(0 <= h['frame'] < n for h in episode['hints'])

def build():
    DST.mkdir(exist_ok=True)
    episodes = [json.loads(line) for line in (TMP/'stages.jsonl').open()]
    initial = {e['id']:e for e in map(json.loads, (TMP/'batch.jsonl').open())}
    paths = list(ROOT.glob('raw/round-0[34]/*/selector*/layout*/episode.json'))
    assert len(episodes) == len(paths) == len(initial) == 2040
    assert {e['id'] for e in episodes} == {id_for(p) for p in paths}
    assert Counter(e['round'] for e in episodes) == {3: 1020, 4: 1020}
    sample = read(TMP/'audit_sample.json')
    audits = {e['id']: e['audit'] for e in sample}
    dense = set(read(TMP/'targets_first.json')) | set(read(TMP/'targets.json'))
    review = {}
    for line in (TMP/'reviewed.tsv').read_text().splitlines():
        key, status, value, note = line.split('\t')
        assert key in dense and key not in review
        review[key] = (status, points(value), note)

    for episode in episodes:
        ident = episode['id']
        if episode['task'] == 'fold_clothes':
            episode['hints'] = [h for h in episode['hints'] if h.get('source') != 'subgoal_screen']
            episode['status'] = initial[ident]['status']
        audit = audits.get(ident)
        if audit:
            episode['frame_review'] = {'coverage': 'three_view_dense' if audit in dense else 'head_overview'}
        if audit in review:
            status, events, notes = review[audit]
            removed = [item for item in episode['events'] if not any(abs(p['a']-item['a']) < 25 for p in events)]
            if status == 'pending':
                episode['hints'].extend({'frame': item['a'], 'reason': '首轮自动候选，事件边界仍需回看。',
                                         'source': 'previous_candidate'} for item in removed)
            episode.update(status=status, events=events, notes=notes, evidence=[],
                           method='video_frame_review' if status == 'labeled' else 'video_frame_review_partial')
        elif audit in dense and not episode['success']:
            episode['status'] = 'pending'
        episode['notes'] = episode['notes'].replace('；', '。')
        validate(episode)
    episodes.sort(key=lambda e: (e['round'], e['task'], e['selector'], e['layout']))
    metadata = {
        'rounds': ['round-03', 'round-04'],
        'frame_index_base': 0, 'fps': 25,
        'review_method': {
            'labeled': '基于全程头部抽帧和局部三机位画面复核，已给出 A/B 结论。',
            'automatic': '自动初标，点位未逐条做视觉确认。',
            'pending': '优先复核。可能含自动候选、已局部确认的点位，或尚未定位点位。',
        },
    }
    records = []
    for episode in episodes:
        row = {k:episode[k] for k in RECORD_FIELDS}
        for field in ('evidence', 'frame_review'):
            if episode.get(field):
                row[field] = episode[field]
        records.append(row)
    save(JSON_FILE, json.dumps({**metadata, 'episodes': records}, ensure_ascii=False, indent=2)+'\n')
    payload = json.dumps({**metadata,'tasks': TASKS, 'episodes': episodes}, ensure_ascii=False,
                         separators=(',', ':')).replace('</','<\\/')
    page = (TMP.parent/'sim-ab-full/review_template.html').read_text()
    page = (page.replace('r1 / r2','round-03 / round-04')
            .replace('value="1">r1','value="3">round-03')
            .replace('value="2">r2','value="4">round-04')
            .replace('sim-ab-r1-r2-20261202-v1','sim-ab-round03-round04-20261202-v1')
            .replace('event_points_ab_r1_r2.json', JSON_FILE)
            .replace("if (!local[id] && item.evidence?.length)", "if (item.frame_review) record.frame_review=item.frame_review;\n    if (!local[id] && item.evidence?.length)"))
    assert page.count('__DATA__') == 1
    save(HTML_FILE, page.replace('__DATA__',payload))
    guide = (OLD/'AB_ANNOTATION_GUIDE.md').read_text()
    guide = guide.replace('event_points_ab_r1_r2.json', JSON_FILE).replace('event_video_review_r1_r2.html', HTML_FILE)
    guide = guide.replace('r1 / r2 全量点标注', 'round-03 / round-04 全量点标注')
    save('AB_ANNOTATION_GUIDE.md', guide)
    pending = [e for e in episodes if e['status']=='pending']
    cols = ['id','round','task','selector','layout','success','method','a_frames','b_frames',
            'subgoal_hint_frames','head','left_wrist','right_wrist','notes']
    tmp_queue = DST/(QUEUE_FILE+'.tmp')
    with tmp_queue.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, cols, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        for e in sorted(pending,key=lambda e:(not any(h.get('source')=='subgoal_screen' for h in e['hints']),
                                              bool(e['events']),e['round'],e['task'],e['selector'],e['layout'])):
            writer.writerow({**{k:e[k] for k in cols if k in e}, **e['videos'],
                'a_frames': ','.join(str(p['a']) for p in e['events']),
                'b_frames': ','.join(str(p.get('b','')) for p in e['events']),
                'subgoal_hint_frames': ','.join(str(h['frame']) for h in e['hints'] if h.get('source')=='subgoal_screen')})
    tmp_queue.replace(DST/QUEUE_FILE)
    counts = Counter(e['status'] for e in episodes)
    reviews = Counter(e['frame_review']['coverage'] for e in episodes if 'frame_review' in e)
    assert sum(reviews.values()) == 120 and reviews['three_view_dense'] == len(dense)
    partial = sum(e['method']=='video_frame_review_partial' and bool(e['events']) for e in episodes)
    report = [
        '# RoboDojo round-03 / round-04 问题事件标注', '',
        '两轮各 1,020 条。每个事件存最早可见征兆点 a，以及同一子目标重新取得持续进展时的可选恢复点 b。帧号从 0 开始，视频为 25 fps。', '',
        '| 任务 | 每轮轨迹 | 含点位轨迹 | a | b | 优先复核 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for task, spec in TASKS.items():
        rows = [e for e in episodes if e['task'] == task]
        n = len(rows)//2
        pts = [p for e in rows for p in e['events']]
        report.append(f"| {spec['name']} | {n} | {sum(bool(e['events']) for e in rows)} | {len(pts)} | {sum('b' in p for p in pts)} | {sum(e['status']=='pending' for e in rows)} |")
    report += [
        '', '## 视频抽帧复核', '',
        '按轮次和任务分层抽取，每组 10 条，共 120 条。每条先看均匀分布于全程的 12 帧，再加入候选事件及子目标提示附近的画面。抽样含自动候选、失败无点和成功对照。',
        f'其中 {len(dense)} 条做了三机位加密复核，共 88 个片段。每个片段取中心帧前 8、4 帧、中心帧及后 4、8、16 帧，接近片尾时取实际可用帧。按镜头可见的动作和后续结果判断。',
        f"有 {counts['labeled']} 条给出了视频抽帧结论，另有 {partial} 条补入局部确认的点位并保留优先复核状态。JSON 的 `frame_review` 记录抽帧覆盖范围。",
        '', '麻将复核同时检查同牌面三张手牌是否在推牌阶段全部翻开，以及之后备用牌的抓取和摆放。叠衣复核发现几个固定时刻的提示落在正常松爪阶段，本批撤下这类提示，保留逐条根据腕部画面确认的袖口和下摆问题。',
        '', '## 状态', '',
        f"- `labeled` {counts['labeled']} 条，完成抽帧结论。",
        f"- `automatic` {counts['automatic']} 条，保留初标。",
        f"- `pending` {counts['pending']} 条，含 {sum(not e['events'] for e in pending)} 条尚无点位。",
        '', '打开复核页可切换轮次和任务、同步播放三机位、逐帧查看、修改点位和导出 JSON。', '',
        f'- [全量标注 JSON]({JSON_FILE})',
        f'- [三机位视频复核页]({HTML_FILE})',
        f'- [优先复核清单]({QUEUE_FILE})',
        '- [A/B 标注标准](AB_ANNOTATION_GUIDE.md)', '',
    ]
    save('README.md','\n'.join(report))
    print(counts, reviews, partial, len(pending), sum(bool(e['score_curve']) for e in episodes))
    print(DST)

if __name__ == '__main__':
    build()
