from mahjong_review import TMP,review_frames,DIR
from collections import Counter
import json

eps=json.loads((DIR/'episodes.json').read_text())
notes={
 'P':'头部阶段帧可见翻牌、交接和落位顺次推进，抽帧未见明显持续受阻。',
 'Y':'头部阶段帧可见主体动作推进，后段个别牌有明显位移，需按目标牌与邻牌区分。',
 'E':'头部阶段帧可见推牌阶段末仍有目标组姿态可疑；牌面、夹爪撤离及恢复需对照腕部。',
 'L':'头部阶段帧可见放备用牌或交接之后，有牌倾斜、错位或离开原列；可见起点需加密。',
 'X':'推牌阶段与后续取放阶段各有可疑状态；两处边界与事件是否独立需对照腕部。',
 'U':'头部阶段帧未能稳定辨认出独立故障边界，需结合腕部复核。'
}
r=[]
fine={}
p=TMP/'mj_extra.json'
if p.exists():fine={int(k):v for k,v in json.loads(p.read_text()).items()}
for line in (TMP/'mj_notes.tsv').read_text().splitlines():
 start,*cs=line.split()
 assert len(cs)==10
 for offset,c in enumerate(cs):
  n=int(start)+offset
  e=eps[n]
  row={'id':e['id'],'coverage':'head_overview','head_frames':review_frames(e),'review_notes':notes[c]}
  if e['status']!='labeled' and (c in ('X','E','U') or c=='L' and not e['events']):
   row['status']='pending'
  row.update(fine.get(n,{}))
  if e['status']=='labeled':
   row.pop('events',None)
   row.pop('status',None)
  r.append(row)
assert len({e['id'] for e in r})==len(r)
target=TMP/'visual_mahjong.jsonl'
tmp=target.with_suffix('.tmp')
tmp.write_text(''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in r))
tmp.replace(target)
print(len(r),Counter((e['coverage'],e.get('status'),'events' in e) for e in r))
