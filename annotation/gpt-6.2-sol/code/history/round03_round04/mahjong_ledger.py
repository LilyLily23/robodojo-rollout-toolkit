import csv, json
from pathlib import Path
P = Path('/tmp/sim-ab-raw')
DATA = sorted((e for e in map(json.loads,(P/'stages.jsonl').open()) if e["task"]=="make_kong"),key=lambda e:(e['round'],e["selector"],e["layout"]))
status_text={
"N":"全程阶段抽帧中，翻牌和备用牌交接、摆放的进展未见明显中断。",
"E":"推牌结束后的同牌面组仍可见未翻开的牌，早期异常边界待核。",
"L":"后段备用牌交接或摆放后的牌列出现可见偏离，边界待核。",
"M":"推牌退出时牌列或同牌面组已有偏离，后段处理也有疑点，先后边界待核。",
"U":"阶段画面存在遮挡或偏离难定性，已看全程抽帧，细节待核。"
}
details_path=P/'mahjong_review'/'detailrows.json'
details=json.loads(details_path.read_text()) if details_path.exists() else {}
with (P/'visual_mahjong.jsonl.tmp').open('w') as fp:
 for line in (P/'mahjong_review'/'rows.tsv').read_text().splitlines():
  idx,*txt=line.split()
  codes=''.join(txt)
  assert len(codes)==10,(idx,codes)
  for j,c in enumerate(codes):
   row=int(idx)*10+j
   e=DATA[row]
   res=dict(id=e['id'],coverage='head_overview',review_notes=status_text[c])
   if c!='N' and (e['success'] or (c in 'EM' and not any(x['a']<240 for x in e['events']))):
    res['status']='pending'
   if str(row) in details:
    res.update(details[str(row)])
   fp.write(json.dumps(res,ensure_ascii=False)+'\n')
(P/'visual_mahjong.jsonl.tmp').replace(P/'visual_mahjong.jsonl')
