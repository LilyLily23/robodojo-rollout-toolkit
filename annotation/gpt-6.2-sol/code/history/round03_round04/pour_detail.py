import json
from collections import defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from PIL import Image,ImageDraw
from audit import decode,VIEWS
p=Path('/tmp/sim-ab-raw/pour_review')
episodes=json.loads((p/'episodes.json').read_text())
centers={
    0:[140,269],12:[74,110],21:[30,315,370],34:[34],36:[91,177],
    43:[53,305],45:[86,150,329],46:[91,127],58:[28,387],
    73:[41,348],75:[40,308],80:[184],81:[132],91:[59,265,300],
    92:[47,264],98:[104,190],99:[106,187,316],104:[45,211],
    108:[152,353],123:[52,251],136:[279],141:[162,239,396],143:[233],
    150:[28,245],152:[98,120],168:[119,170],169:[90,169],171:[131,160],
    186:[96],193:[40,350],195:[208,390],201:[365],205:[157],210:[224,293,395],
    215:[55,200],227:[145,233],242:[25,397],243:[105,147],249:[212,262],
    259:[45,211],269:[40,282],274:[131],275:[111,129],279:[176],
    313:[28,380],315:[38,286],316:[41,336],321:[155],325:[125,181],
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
