import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from PIL import Image,ImageDraw
import numpy as np
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,'/tmp/sim-ab-raw')
from audit import decode

root=Path('/tmp/sim-ab-r12-visual')
dst=root/'pour_review'
dst.mkdir(exist_ok=True)
eps=sorted((e for e in map(json.loads, (root/'pour_source.jsonl').open()) if e['task']=='pour_liquid_into_cup'),key=lambda x:(x['round'],x['selector'],x['layout']))
PAGE=15
def row(x):
    k,e=x
    n=e['frames']
    a=[p['a'] for p in e['events'][:2]]
    b=[p['b'] for p in e['events'] if 'b' in p][:1]
    head=sorted(set(np.linspace(0,n-1,10,dtype=int).tolist()+a+b))
    source=decode(e,'head',set(head))
    w,h=88,62
    img=Image.new('RGB',(w*13,h+23),'#17242b')
    d=ImageDraw.Draw(img)
    d.text((2,1),f'{k:03} r{e["round"]}s{e["selector"]}l{e["layout"]} {"PASS" if e["success"] else "FAIL"} {e["events"]}',fill='white')
    for i,f in enumerate(head):
        img.paste(source[f].resize((w,h)),(i*w,12))
        d.text((i*w+3,12+h),str(f),fill='#fcb275' if f in a else '#6cf3d0' if f in b else 'white')
    return img

def page(i,rows):
    w,h=rows[0].size
    s=Image.new('RGB',(w,len(rows)*h),'#17242b')
    for j,r in enumerate(rows):s.paste(r,(0,j*h))
    s.save(dst/f'{i:02}.jpg',quality=89)

if __name__=='__main__':
    with (dst/'episodes.json').open('w') as f:json.dump(eps,f,ensure_ascii=False)
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=[]
        for n,r in enumerate(pool.map(row,enumerate(eps),chunksize=3),1):
            rows.append(r)
            if len(rows)==PAGE or n==len(eps):
                page((n-1)//PAGE,rows)
                rows=[]
