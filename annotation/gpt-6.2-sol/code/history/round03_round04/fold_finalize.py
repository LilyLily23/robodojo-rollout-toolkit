import json
from fold_visual import EPISODES
from fold_dense import CASES

NAME='/tmp/sim-ab-raw/visual_fold.jsonl'
rows={e['id']:e for e in map(json.loads,open(NAME))}
assert len(rows)==330
overrides={
 '3-2-18': (260,'左腕显示翻折时下摆靠左一端从夹指之间散开，右爪仍握着另一端。布边随后垂在衣身外。片尾前的再次抓取有动作，尚不能确认原下摆已压到衣身上。'),
 '4-0-48': (261,'翻下摆时左侧布边滑离夹指，头部画面随后仍见下摆不对称外伸。后段重复整理是否恢复需再核。'),
 '4-1-40': (256,'双爪上翻时，左腕显示带白色缎带的下摆边离开夹指位置，随后该侧三角形下摆留在衣身外。后段是否恢复需再核。'),
 '4-2-7': (256,'左腕显示下摆一角在另一侧仍被夹紧时先脱离夹指。随后头部画面可见该角持续伸出，后段是否恢复需再核。'),
 '4-2-39': (259,'左腕可见带星纹的下摆一边朝夹指外滑落，右侧仍被夹持。头部画面随后显示该侧仍未收进折面，后段是否恢复需再核。'),
}
notes={
 '3-0-29':'对照同布局的成功视频，首次折下摆动作近似；后续重整时布料变形明显，首个受阻边界仍待确定。',
 '3-0-37':'头部画面显示首次折叠后形成较整齐的折面，后面右爪再次接近时衣身边缘发生变化。复看未能区分正常再整理和局部折面被带出。',
 '3-1-21':'下摆左侧在双爪撤离后仍有外伸；腕部看得到布边变化，确切发生在移布还是撤爪时仍有歧义。',
 '3-1-26':'片尾的再次夹持使蓝布堆由紧凑转为外伸，片尾几帧尚无法确认该动作本身受阻。',
 '3-2-43':'对照同布局初标候选后，原始折叠变形更轻，腕部未确认到尖锐的掉落边界。保留疑点。',
 '4-0-31':'首次翻下摆和同布局成功轨迹相近，约第 285 帧之后保留外伸布角；仍缺可独立确认的最早异常一帧。',
 '4-1-39':'三机位加密显示首次松爪时仍成团，之后随布进入第二次整理变得明显外伸，首点仍待核。',
 '4-2-30':'片尾头部显示两夹爪均已撤离，衣身仍有一角外伸，三机位未确认该异常始于第一次退出的哪一步。',
}
for ep in EPISODES:
    key=f"{ep['round']}-{ep['selector']}-{ep['layout']}"
    row=rows[ep['id']]
    if key in CASES:
        row['coverage']='three_view_dense'
    if key in notes:
        row['review_notes']=notes[key]
        row['status']='pending'
    if key in overrides:
        a,note=overrides[key]
        assert not ep['events'] and 0<=a<ep['frames']
        row.update(events=[{'a': a}],notes=note,status='pending')
with open(NAME+'.tmp','w') as f:
    for row in rows.values():
        f.write(json.dumps(row,ensure_ascii=False)+'\n')
from pathlib import Path
Path(NAME+'.tmp').replace(NAME)
from collections import Counter
print(Counter(x['coverage'] for x in rows.values()),sum('events' in e for e in rows.values()),sum('review_notes' in e for e in rows.values()))
