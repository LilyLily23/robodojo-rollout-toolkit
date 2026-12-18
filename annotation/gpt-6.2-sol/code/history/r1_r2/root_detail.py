from audit import *
from itertools import chain
CASE={1:[1,14,15,31,40,45],2:[2,6,11,35,37,51]}
def scan(e):
    hints=[h['frame'] for h in e['hints'] if '牌组' in h['reason'] or '目标牌仍' in h['reason']]
    a=hints[0] if hints else 180
    centers=[170,209,224] if a<195 else [216,229]
    centers += [353,370]
    e['audit']=f"{e['round']}{e['layout']:02}"
    return e, detail((e,centers))
es=[e for e in map(json.loads,(TMP/'stages.jsonl').open()) if e['task']=='make_kong' and e['selector']==0 and e['layout'] in CASE[e['round']]]
es.sort(key=lambda e:(e['round'],e['layout']))
with ProcessPoolExecutor(max_workers=4) as pool:
 for i,(e,rs) in enumerate(pool.map(scan,es)):
    pages(rs,f'root_{e["audit"]}',6,col=2)
    print(e['audit'],e['id'],e['events'],e['method'],[h['frame'] for h in e['hints'] if '牌组' in h['reason']],flush=True)
