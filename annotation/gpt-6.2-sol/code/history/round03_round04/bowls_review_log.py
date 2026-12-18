import json
import sys
from pathlib import Path
D=Path('/tmp/sim-ab-raw/bowls_review')
E=json.loads((D/'episodes.json').read_text())
out=D.parent/'visual_bowls.jsonl'
codes={
'N':'全程抽帧可见碗依次汇合并最终稳定成摞，抽帧未见明显持续受阻。',
'R':'全程抽帧可见碗曾分开或多次尝试，终局成摞，事件和恢复边界待细核。',
'S':'全程抽帧可见终局仍有碗留在碗摞外，受阻点需结合接触附近画面确认。',
'G':'全程抽帧可见多次接近碗沿，仍未形成稳定抬碗或嵌套。',
'T':'碗在接触或摆放后倾斜、移动，后续未稳定成摞，事件边界需结合近帧。',
'E':'全程抽帧可见碗最终集中为一摞，原始失败的可见原因仍不明确。'
}
def record(page, marks):
 info=json.loads((D/f'{page:02}.json').read_text())
 assert len(info)==len(marks), (page,len(info),len(marks))
 existing={x['id']:x for x in map(json.loads,out.open())} if out.exists() else {}
 for (i,frames),s in zip(info.items(),marks):
  e=E[int(i)]
  assert e['id'] not in existing
  existing[e['id']]={'id':e['id'],'coverage':'head_overview','overview_observation':codes[s], 'overview_frames':frames}
 tmp=out.with_suffix('.tmp')
 tmp.write_text(''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in existing.values()))
 tmp.replace(out)
if __name__=='__main__':
 for spec in sys.argv[1:]:
  page,marks=spec.split(':')
  record(int(page),marks)
