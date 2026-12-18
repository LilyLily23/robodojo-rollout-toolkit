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
   19:[112,179],21:[34,74,331,348],46:[103,119],57:[155,208,359],
   77:[40,387],88:[66,147],92:[158],105:[49,85],113:[50,219,233],
   124:[73,85],136:[44,78,221],158:[78,109],164:[277],
   166:[95,263],168:[103,261,330],175:[141,202],183:[46,299,350],
   188:[111,149],200:[41,395],204:[35,269,329],209:[73,320,353],
   212:[40,202],215:[80,89],219:[57,104,189],222:[114,154],
   227:[41,257,322],232:[41,230,268],237:[64,269],242:[32,121,365],
   252:[40,278,382],256:[47,249],266:[60,139],288:[149],296:[50,201],
   301:[43,200,248],308:[60,275],315:[19,280,339],319:[89,117],
   322:[79,168,307],329:[133,203,329]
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
                    page.save(p/f'dense{pg:02}.jpg',quality=88)
                    pg+=1
                    batch=[]
        if batch:
            page=Image.new('RGB',(batch[0].width,len(batch)*batch[0].height),'#17242b')
            for j,r in enumerate(batch):page.paste(r,(0,j*r.height))
            page.save(p/f'dense{pg:02}.jpg',quality=88)
