import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import av
import numpy as np
from PIL import Image, ImageDraw
D=Path('/tmp/sim-ab-r12-visual')
ROOT=Path('/media/star/Work/Sim/delivery_20261201')
OUT=D/'bottle_overviews'
OUT.mkdir(exist_ok=True)
W,H=121,74
BATCH=12
def draw(task):
    i,ep=task
    n=ep['frames']
    primary=np.linspace(0,n-1,10,dtype=int).tolist()
    a=[e['a'] for e in ep['events']]
    b=[e['b'] for e in ep['events'] if 'b' in e]
    h=[x['frame'] for x in ep['hints'] if x.get('source')=='subgoal_screen']
    wanted=sorted(set(primary+a[:2]+b[:1]+h[:1]))
    by_frame={}
    with av.open(str(ROOT/ep['videos']['head'])) as container:
        for k,f in enumerate(container.decode(video=0)):
            if k in wanted:
                im=f.to_image()
                w,h_=im.size
                by_frame[k]=im.crop((int(w*.03),int(h_*.31),int(w*.91),int(h_*.85))).resize((W,H))
            if k==wanted[-1]:break
    assert set(by_frame)==set(wanted)
    row=Image.new('RGB',(W*14,H+22),'#17242b')
    d=ImageDraw.Draw(row)
    d.text((3,0),f"B{i:03} r{ep['round']}/s{ep['selector']}/l{ep['layout']} {'PASS' if ep['success'] else 'FAIL'}   {ep['events']}   subgoal {h}",fill='white')
    for j,p in enumerate(wanted):
        row.paste(by_frame[p],(j*W,11))
        d.text((j*W+3,11+H),str(p),fill='#ffac7e' if p in a else '#9cedd9' if p in b else '#e9dc8b' if p in h else 'white')
    return row
if __name__=='__main__':
    eps=sorted([e for e in map(json.loads,(D/'bottle_eps.jsonl').open()) if e['task']=='put_bottles_into_dustbin'],key=lambda e:(e['round'],e['selector'],e['layout']))
    assert len(eps)==330
    (OUT/'eps.json').write_text(json.dumps(eps))
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows=iter(pool.map(draw,enumerate(eps),chunksize=1))
        for i in range(0,len(eps),BATCH):
            size=min(BATCH,len(eps)-i)
            canvas=Image.new('RGB',(W*14,(H+22)*size),'#17242b')
            for j in range(size):
                canvas.paste(next(rows),(0,j*(H+22)))
            canvas.save(OUT/f'{i//BATCH:02}.jpg',quality=88)
