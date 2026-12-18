from audit import *
from itertools import chain
roots={r['id']:r for r in map(json.loads,(TMP/'visual_root.jsonl').open()) if r.get('events')}

def collect(ep):
    r=roots[ep['id']]
    windows=[[i for i in range(p['a']-4,p['a']+5)] for p in r['events']]
    points=set(chain.from_iterable(windows))
    by={cam:decode(ep,cam,points) for cam in VIEWS}
    w,h=132,74
    rows=[]
    for window in windows:
        row=Image.new('RGB',(w*len(window),3*h+23),'#17242b')
        d=ImageDraw.Draw(row)
        d.text((3,0),ep['id'],fill='white')
        for j,p in enumerate(window):
            d.text((j*w+3,11),str(p),fill='white')
            for i,cam in enumerate(VIEWS):
                row.paste(by[cam][p].resize((w,h)),(j*w,23+i*h))
        rows.append(row)
    return rows

eps=[e for e in map(json.loads,(TMP/'stages.jsonl').open()) if e['id'] in roots]
with ProcessPoolExecutor(max_workers=4) as pool:
    pages(list(chain.from_iterable(pool.map(collect,eps))),'root_fine',3)
