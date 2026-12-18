import json
from collections import defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from PIL import Image,ImageDraw
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,'/tmp/sim-ab-raw')
from audit import decode,VIEWS
p=Path('/tmp/sim-ab-r12-visual/pour_review')
episodes=json.loads((p/'episodes.json').read_text())
centers={
   21:[39,345],77:[400],113:[192,224],136:[79,186],
   183:[277,345],200:[358],204:[278,329],209:[307,331],
   212:[165,196],227:[263,321],232:[203],252:[275,388],
   256:[227],301:[163],308:[248],315:[348],329:[199],
}
def make(pair):
    i,cs=pair
    e=episodes[i]
    want={max(0,min(e['frames']-1,c+d)) for c in cs for d in (-18,-10,-6,-3,0,3,6,10,18)}
    views={cam:decode(e,cam,want) for cam in VIEWS}
    w,h=106,71
    rows=[]
    for c in cs:
        ns=sorted({max(0,min(e['frames']-1,c+d)) for d in (-18,-10,-6,-3,0,3,6,10,18)})
        row=Image.new('RGB',(w*9,h*3+13),'#17242b')
        d=ImageDraw.Draw(row)
        for j,k in enumerate(ns):
            for l,cam in enumerate(VIEWS):
                row.paste(views[cam][k].resize((w,h)),(j*w,l*h+13))
            d.text((2+j*w,0),f'{i:03} | {k}' if j==0 else str(k),fill='white')
        rows.append(row)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=8) as pool:
        batch=[]
        pg=0
        for rows in pool.map(make,centers.items()):
            for row in rows:
                batch.append(row)
                if len(batch)==6:
                    page=Image.new('RGB',(batch[0].width,6*batch[0].height),'#17242b')
                    for j,r in enumerate(batch):page.paste(r,(0,j*r.height))
                    page.save(p/f'fine{pg:02}.jpg',quality=88)
                    pg+=1
                    batch=[]
        if batch:
            page=Image.new('RGB',(batch[0].width,len(batch)*batch[0].height),'#17242b')
            for j,r in enumerate(batch):page.paste(r,(0,j*r.height))
            page.save(p/f'fine{pg:02}.jpg',quality=88)
