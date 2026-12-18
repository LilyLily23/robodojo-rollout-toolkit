import json
from pathlib import Path
points = {
 'clean1_make_kong_s0_l1': ([214,347], '右腕撤离时两张同牌面竹纹牌已翻开，第三张仍斜在手牌列。之后右手摆备用牌，旁边的牌被带偏并离开原站位。'),
 'clean1_make_kong_s0_l14': ([215,352], '左腕撤离时只两张同牌面的红图案牌翻开，另一张斜立。后续右手摆备用牌，邻近绿背牌向桌前倒出。'),
 'clean1_make_kong_s0_l15': ([223], '右腕结束处理时两张八万翻开，第三张仍留在手牌列，左腕已转向取备用牌。'),
 'clean1_make_kong_s0_l31': ([215], '左手离开原牌列并转向取备用牌时，目标组两张三万翻开，第三张仍未平放。'),
 'clean1_make_kong_s0_l40': ([215], '右腕撤离时两张同牌面手牌已翻开，第三张仍斜靠手牌列。'),
 'clean2_make_kong_s0_l37': ([227], '右腕退开时两张白板翻开，第三张仍斜在手牌列。左手取备用牌后再次尝试靠近牌组，已检查的片段仍未出现补翻。'),
}
controls = ['clean1_make_kong_s0_l45','clean2_make_kong_s0_l6','clean2_make_kong_s0_l11','clean2_make_kong_s0_l35','clean2_make_kong_s0_l51']
with Path('visual_root.jsonl').open('w') as f:
 for ident,(fs,note) in points.items():
    row=dict(id=ident,coverage='three_view_dense',status='pending',events=[{'a':frame} for frame in fs],notes=note)
    f.write(json.dumps(row,ensure_ascii=False)+'\n')
 for ident in controls:
    row=dict(id=ident,coverage='three_view_dense',review_notes='对照腕部画面，推牌阶段结束前三张目标手牌均已翻开。')
    f.write(json.dumps(row,ensure_ascii=False)+'\n')
 row=dict(id='clean2_make_kong_s0_l2',coverage='three_view_dense',status='pending',
          review_notes='三张南风牌在推牌阶段均已翻开，后段备用牌落位方向有变化，第 369 帧附近的边界仍待核。')
 f.write(json.dumps(row,ensure_ascii=False)+'\n')
