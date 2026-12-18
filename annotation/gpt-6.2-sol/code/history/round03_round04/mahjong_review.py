from audit import *
from PIL import Image, ImageDraw
from collections import Counter
import os, sys

DIR = TMP/'mahjong_review'
DIR.mkdir(exist_ok=True)
ROWS=10
SIZE=(111,62)
W,H=SIZE
eps=[e for e in map(json.loads, (TMP/'stages.jsonl').open()) if e['task']=='make_kong']
eps.sort(key=lambda e:(e['round'],e['selector'],e['layout']))
assert len(eps)==390

def review_frames(ep, w=None):
    last=ep['frames']-1
    if last<420:
        search=[0,57,110,155,195,227,256,285,316,346,366,last]
        frames=sorted(set(min(last,k) for k in search))
        while len(frames)<12:
            a,b=max(zip(frames,frames[1:]),key=lambda x:x[1]-x[0])
            frames.append((a+b)//2)
            frames.sort()
    else:
        frames=[0,55,115,154,194,226,252,295,347,382,465,last]
    return frames

def detail_decode(ep,cam,wanted):
    out={}
    with av.open(str(ROOT/ep['videos'][cam])) as c:
        for i,f in enumerate(c.decode(video=0)):
            if i in wanted:
                im=f.to_image()
                w,h=im.size
                if cam=='head':
                    box=(.13,.32,.87,.69)
                    im=im.crop((int(w*box[0]),int(h*box[1]),int(w*box[2]),int(h*box[3])))
                out[i]=im
                if len(out)==len(wanted):break
    assert out.keys()==wanted,(ep['id'],cam)
    return out

def make_row(p):
    i,ep=p
    frames=review_frames(ep)
    im=detail_decode(ep,'head',set(frames))
    r=Image.new('RGB',(12*W,H+29),'#17242b')
    d=ImageDraw.Draw(r)
    events=','.join(str(e['a'])+((':'+str(e['b'])) if 'b' in e else '') for e in ep['events'])
    pending=' '.join(h['reason'].split('，')[0].split('有 ')[-1] for h in ep['hints'] if h['source']=='subgoal_screen')
    hints=','.join(str(h['frame']) for h in ep['hints'] if h['source']=='subgoal_screen')
    title=f"{i:03d}  R{ep['round']} S{ep['selector']} L{ep['layout']:02d} {'PASS' if ep['success'] else 'FAIL'}  candidate {events or '-'} hint {hints or '-'}"
    d.text((3,0),title,fill='white')
    for j,k in enumerate(frames):
        r.paste(im[k].resize(SIZE), (j*W,14))
        d.text((j*W+2,H+15),str(k),fill='#aaa' if k==0 else '#fff')
    return r

def page(idx):
    rows=[make_row((i,eps[i])) for i in range(idx*ROWS,min(idx*ROWS+ROWS,len(eps)))]
    result=Image.new('RGB',(rows[0].width,sum(im.height for im in rows)),'#17242b')
    for i,im in enumerate(rows):result.paste(im,(0,i*im.height))
    result.save(DIR/f'{idx:02d}.jpg',quality=92)
    return idx

def dense(k):
    row,windows=k
    ep=eps[row]
    wanted=sorted(set(i for w in windows for i in range(max(0,w-15),min(ep['frames'],w+20),4)))
    for cam in VIEWS:
        pr=detail_decode(ep,cam,set(wanted))
        tw,th=(180,112) if cam=='head' else (180,135)
        sh=Image.new('RGB',(tw*8,(th+21)*((len(wanted)+7)//8)),'#17242b')
        d=ImageDraw.Draw(sh)
        for j,t in enumerate(wanted):
            x,y=(j%8)*tw,(j//8)*(th+21)
            sh.paste(pr[t].resize((tw,th)),(x,y+19))
            d.text((x+3,y+2),f'{row:03d} {cam} @{t}',fill='white')
        sh.save(DIR/f'd{row:03d}-{cam}.jpg',quality=93)
    return row

if __name__=='__main__':
    if len(sys.argv)==1:
        with ProcessPoolExecutor(max_workers=5) as pool:
            for i in pool.map(page,range(39),chunksize=1):print(f'{i:02d}',flush=True)
    else:
        windows=[(int(a.split(':')[0]),[int(v) for v in a.split(':')[1].split(',')]) for a in sys.argv[1:]]
        with ProcessPoolExecutor(max_workers=5) as pool:
            for i in pool.map(dense,windows): print(i,flush=True)
