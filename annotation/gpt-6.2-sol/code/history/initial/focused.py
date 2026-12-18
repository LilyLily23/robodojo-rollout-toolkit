import json
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from PIL import Image, ImageDraw
from full import *

def frame_view(args):
    ep,centers=args
    n=ep['frames']
    offsets=(-8,-3,0,4,10)
    indices={max(0,min(n-1,p+d)) for p in centers for d in offsets}
    imgs={}
    for camera,path in ep['videos'].items():
        decoded={}
        with av.open(str(ROOT/path)) as c:
            for i,f in enumerate(c.decode(video=0)):
                if i in indices:
                    p=f.to_image()
                    w,h=p.size
                    if camera=='head':
                        if ep['task']=='pour_liquid_into_cup':
                            p=p.crop((int(w*.27),int(h*.27),int(w*.73),int(h*.59)))
                        else:p=p.crop((int(w*.045),int(h*.27),int(w*.955),int(h*.83)))
                    decoded[i]=p.resize((114,83),Image.Resampling.LANCZOS)
                    if len(decoded)==len(indices):break
        imgs[camera]=decoded
    rows=[]
    for i,a in enumerate(centers):
        w,h=114,83
        out=Image.new('RGB',(5*w,h*3+24),'#112027'); g=ImageDraw.Draw(out)
        g.text((2,0),f"{ep['id']}  {a}  {i+1}/{len(centers)}",fill='white')
        for k,d in enumerate(offsets):
            j=max(0,min(n-1,a+d))
            g.text((k*w+4,12),str(j),fill='cyan' if d==0 else 'white')
            for cam, view in imgs.items():
                out.paste(view[j],(k*w,24+VIEWS.index(cam)*h))
        rows.append(out)
    return ep['task'],rows

if __name__=='__main__':
    eps={ep['id']:ep for ep in map(json.loads,(TMP/'batch.jsonl').open())}
    targets=read(TMP/'targets.json')
    work=[(eps[k],v) for k,v in targets.items()]
    with ProcessPoolExecutor(max_workers=10) as pool:
        result=list(pool.map(frame_view,work))
    grouped=defaultdict(list)
    for task,rows in result:grouped[task]+=rows
    for task,rows in grouped.items():
        for k in range(0,len(rows),6):
            page=rows[k:k+6]; w,h=page[0].size
            out=Image.new('RGB',(w*2,h*((len(page)+1)//2)),'#112027')
            for j,img in enumerate(page):
                out.paste(img,((j%2)*w,(j//2)*h))
            out.save(TMP/f'focus_{task}_{k//6}.jpg',quality=91)
