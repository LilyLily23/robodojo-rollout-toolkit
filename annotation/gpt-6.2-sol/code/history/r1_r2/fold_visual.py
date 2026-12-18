import json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from PIL import Image,ImageDraw,ImageFont
import sys
sys.path.insert(0, "/tmp/sim-ab-raw")
from audit import decode

BASE=Path(__file__).parent
FOLDER=BASE/'fold_sheets'
FOLDER.mkdir(exist_ok=True)
EPISODES=sorted((e for e in (json.loads(l) for l in (BASE/'fold_episodes.jsonl').open()) if e['task']=='fold_clothes'),key=lambda e: (e['round'],e['selector'],e['layout']))
F=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12)
NU=9
PER=11

def tiles(ep):
    n=ep['frames']
    frames=([0,64,106,151,194,230,265,290,n-1] if n < 400
            else [0,104,192,246,284,327,398,460,n-1])
    frames=sorted(set(min(t,n-1) for t in frames))
    while len(frames) < NU:
        point=(frames[-2]+frames[-1])//2
        if point <= frames[-2]: point=frames[0]+1
        frames=sorted(set([*frames, point]))
    ims=decode(ep,'head',set(frames))
    return ep,frames,[ims[f].crop((89,0,ims[f].width-92,ims[f].height-20)).resize((111,72)) for f in frames]

def compose(i,batch):
    canvas=Image.new('RGB',(NU*111, (72+17)*len(batch)), '#101a21')
    draw=ImageDraw.Draw(canvas)
    for j,(ep,frames,ims) in enumerate(batch):
        top=j*89
        cand=' '.join('/'.join(str(v) for v in e.values()) for e in ep['events'])
        label=f"{ep['round']} {ep['selector']}:{ep['layout']:02d} {'OK' if ep['success'] else 'FAIL'} [{cand}]"
        draw.text((1,top), label, '#fff',font=F)
        for k,(n,im) in enumerate(zip(frames,ims)):
            x=k*111
            canvas.paste(im,(x,top+17))
            draw.rounded_rectangle((x+2,top+18,x+27,top+31), radius=2, fill='#17242b')
            draw.text((x+3,top+17),str(n),'#fff',font=F)
    canvas.save(FOLDER/f'{i:02d}.jpg',quality=84)
    (FOLDER/f'{i:02d}.json').write_text(json.dumps([{'id':e['id'],'frames':f,'events':e['events'],'success':e['success']} for e,f,_ in batch]))

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as pool:
        batch=[]
        for e in pool.map(tiles,EPISODES,chunksize=2):
            batch.append(e)
            if len(batch)==PER:
                i=EPISODES.index(batch[0][0])//PER
                compose(i,batch)
                batch=[]
        if batch: compose(len(EPISODES)//PER,batch)
