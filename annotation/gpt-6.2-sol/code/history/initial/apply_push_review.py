import csv,json,re,io
from pathlib import Path
from collections import Counter
from full import ROOT,TMP,TASKS

out=ROOT/'annotation_ab_r1_r2'
jsonfile=out/'event_points_ab_r1_r2.json'
webfile=out/'event_video_review_r1_r2.html'
direct=json.loads(jsonfile.read_text())
html=webfile.read_text()
pattern=r'(<script id="dataset" type="application/json">)(.*?)(</script>)'
m=re.search(pattern,html,re.S)
web=json.loads(m[2])
lookup={r['id']:r for r in web['episodes']}
cases={r['id']:r for r in json.loads((TMP/'push_results.json').read_text())
       if r['stable_end']>=245 and (r['b'] is None or r['b']>=260)}
verified={
 'clean1_make_kong_s0_l11':(169,'左腕撤离时，三张同牌面的手牌中只有两张倒下。余下的一张直到取备用牌时仍竖立，之后也没翻开。'),
 'clean1_make_kong_s0_l13':(232,'推牌已结束，左腕已经转向备用牌。两张目标牌已经翻开，第三张仍留在牌列。'),
 'clean2_make_kong_s2_l37':(232,'右腕退出同牌面牌组后仍有一张目标牌竖立。后续已开始取备用牌。'),
 'clean2_make_kong_s2_l9':(225,'左腕离开牌列，两个相同牌面的牌已翻开，中间仍有一张目标牌留在牌列。'),
}
sample='clean1_make_kong_s0_l11'
before={e['id']:json.dumps(e,sort_keys=True,ensure_ascii=False) for e in direct['episodes']}
for e in direct['episodes']:
    key=e['id']
    if key not in cases:continue
    candidate=cases[key]
    if key in verified:
        a,note=verified[key]
        review={'a':a,'b':None,'object':'matching_group_push','reason':note,
                'source':'video_frame_review'}
        if key==sample:
            note2='右腕送备用牌落位时，牌体在下降过程中可见转偏，随后以歪斜姿态停在牌列末端。'
            e.update(events=[{'a':a},{'a':373}],notes=note+note2,status='labeled',
                     method='video_frame_review_full_batch',
                     evidence=[review,{'a':373,'b':None,'object':'replacement','reason':note2,'source':'video_frame_review'}])
        else:
            e['events']=sorted([*e['events'],{'a':a}],key=lambda p:p['a'])
            e['notes']=note+e['notes']
            e['evidence']=sorted([*e.get('evidence',[]),review],key=lambda p:p['a'])
            e['status']='pending'
    else:
        e['status']='pending'
    if key!=sample:
        review_frame=candidate['a'] if key not in verified else verified[key][0]
        review_text=f"回看推牌结束后的目标牌组。状态记录提示 {candidate['count']}/3 张翻开，并持续到取备用牌附近。"
        lookup[key]['hints'].insert(0,{'frame':review_frame,'reason':review_text})
        if key not in verified:e['notes']+=('。' if not e['notes'].endswith('。') else '')+review_text
    if key==sample:
        lookup[key]['hints'].insert(0,{'frame':169,'reason':'左腕撤离后，同牌面目标牌仍有一张竖立。'})
    lookup[key].update(e)
    points=e['events']
    assert [i['a'] for i in points]==sorted(set(i['a'] for i in points))
    assert all(0<=p['a']<e['frames'] and ('b' not in p or p['a']<p['b']<e['frames']) for p in points)
assert sum(before[e['id']]!=json.dumps(e,sort_keys=True,ensure_ascii=False) for e in direct['episodes'])==len(cases)

def save(path, content):
    temp=path.with_suffix('.tmp')
    temp.write_text(content)
    temp.replace(path)
save(jsonfile,json.dumps(direct,ensure_ascii=False,indent=2)+'\n')
save(webfile,html[:m.start(2)]+json.dumps(web,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')+html[m.end(2):])
qfile=out/'review_queue_r1_r2.tsv'
cols=next(csv.reader(qfile.open(),delimiter='\t'))
q=io.StringIO()
writer=csv.DictWriter(q,cols,delimiter='\t',lineterminator='\n')
writer.writeheader()
for e in sorted((x for x in direct['episodes'] if x['status']=='pending'),
                key=lambda x:(x['id'] not in cases,bool(x['events']),x['round'],x['task'],x['selector'],x['layout'])):
    writer.writerow({**{k:e[k] for k in cols if k in e},**lookup[e['id']]['videos'],
                     'point_count':len(e['events']),
                     'a_frames':','.join(str(x['a']) for x in e['events']),
                     'b_frames':','.join(str(x.get('b','')) for x in e['events'])})
save(qfile,q.getvalue())
rfile=out/'README.md'
r=rfile.read_text()
eps=direct['episodes']
tasks=[(TASKS[t]['name'],[e for e in eps if e['task']==t]) for t in TASKS]+[('合计',eps)]
for label,group in tasks:
    row=[sum(e['round']==n for e in group) for n in (1,2)]
    row += [sum(bool(e['events']) for e in group),sum(len(e['events']) for e in group),
            sum('b' in p for e in group for p in e['events']),sum(e['status']=='pending' for e in group)]
    r=re.sub(rf'^\| {label} \|.*$',f'| {label} | '+ ' | '.join(map(str,row))+' |',r,flags=re.M)
stats=Counter(e['status'] for e in eps)
r=re.sub(r'^- `labeled`.*$',f"- `labeled` {stats['labeled']} 条。有视频抽帧记录。",r,flags=re.M)
r=re.sub(r'^- `automatic` \d+',f"- `automatic` {stats['automatic']}",r,flags=re.M)
r=re.sub(r'^- `pending`.*$',f"- `pending` {stats['pending']} 条。其中 {sum(e['status']=='pending' and not e['events'] for e in eps)} 条的事件列表仍为空。",r,flags=re.M)
r=r.replace('## 文件','''## 麻将推牌漏标复查

两轮 390 条麻将按对手打出的牌匹配同牌面手牌，检查推完后仍有目标牌竖立的情况。132 条触发复核信号，包含已有推牌事件的轨迹。已用视频补核 4 条。其余信号保留为可跳转的回看位置，待核对是否达到事件定义。

`clean1_make_kong_s0_l11` 的 169 帧记录少推一张，373 帧记录后续备用牌落位时转偏。片尾未观察到这两个子目标恢复。

## 文件''')
save(rfile,r)
print(stats,len(cases))
