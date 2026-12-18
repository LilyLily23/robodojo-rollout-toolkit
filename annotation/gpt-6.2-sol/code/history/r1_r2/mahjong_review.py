import av
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from PIL import Image, ImageDraw

TMP=Path('/tmp/sim-ab-r12-visual')
ROOT=Path('/media/star/Work/Sim/delivery_20261201')
DIR=TMP/'mahjong_review'
VIEWS=('head','left_wrist','right_wrist')
ROWS=10
PAGES=39
SIZE=(111,61)
W,H=SIZE

def load():
    html=(ROOT/'annotation_ab_r1_r2/event_video_review_r1_r2.html').read_text()
    source=json.loads(re.search(r'<script id="dataset" type="application/json">(.*?)</script>',html,re.S)[1])['episodes']
    eps=sorted((e for e in source if e['task']=='make_kong'),key=lambda e:(e['round'],e['selector'],e['layout']))
    assert len(eps)==390
    return eps

def review_frames(ep):
    last=ep['frames']-1
    search = [0,57,110,155,195,227,256,285,316,346,366,last] if last<420 else [0,55,115,154,194,226,252,295,347,382,465,last]
    frames=sorted(set(min(last,k) for k in search))
    while len(frames)<12:
        a,b=max(zip(frames,frames[1:]),key=lambda x:x[1]-x[0])
        frames.append((a+b)//2)
        frames.sort()
    return frames

def detail_decode(ep,cam,wanted,crop=True):
    out={}
    with av.open(str(ROOT/ep['videos'][cam])) as c:
        for i,f in enumerate(c.decode(video=0)):
            if i not in wanted:
                continue
            im=f.to_image()
            w,h=im.size
            if cam=='head' and crop:
                box=(.13,.32,.87,.70)
                im=im.crop((int(w*box[0]),int(h*box[1]),int(w*box[2]),int(h*box[3])))
            out[i]=im
            if len(out)==len(wanted):
                break
    assert out.keys()==wanted,(ep['id'],cam,wanted-out.keys())
    return out

def make_row(i,ep):
    frames=review_frames(ep)
    im=detail_decode(ep,'head',set(frames))
    row=Image.new('RGB',(12*W,H+26),'#17242b')
    d=ImageDraw.Draw(row)
    events=','.join(str(e['a'])+((':'+str(e['b'])) if 'b' in e else '') for e in ep['events'])
    hints=','.join(str(h['frame']) for h in ep['hints'] if h['reason'].startswith(('回看推牌结束','左腕撤离')))
    title=f"{i:03d}  R{ep['round']} S{ep['selector']} L{ep['layout']:02d} {'PASS' if ep['success'] else 'FAIL'}  points {events or '-'} push hint {hints or '-'}"
    d.text((3,0),title,fill='white')
    for j,k in enumerate(frames):
        row.paste(im[k].resize(SIZE), (j*W,13))
        d.text((j*W+2,H+14),str(k),fill='#aaa' if k==0 else '#fff')
    return row

def page(args):
    idx,eps=args
    rows=[make_row(i,ep) for i,ep in eps]
    result=Image.new('RGB',(rows[0].width,sum(im.height for im in rows)),'#17242b')
    for i,im in enumerate(rows):
        result.paste(im,(0,i*im.height))
    result.save(DIR/f'{idx:02d}.jpg',quality=90)
    return idx

def dense(args):
    row,ep,windows=args
    offsets=(-8,-4,0,4,8,12,16)
    wanted=sorted(set(i for w in windows for q in offsets if 0<=(i:=w+q)<ep['frames']))
    tw,th=150,81
    sh=Image.new('RGB',(tw*len(offsets),(th+17)*3*len(windows)),'#17242b')
    d=ImageDraw.Draw(sh)
    for k,cam in enumerate(VIEWS):
        pr=detail_decode(ep,cam,set(wanted))
        for i,w in enumerate(windows):
            for j,t in enumerate(w+q for q in offsets):
                if t not in pr:
                    continue
                x,y=j*tw,(i*3+k)*(th+17)
                sh.paste(pr[t].resize((tw,th)),(x,y+16))
                d.text((x+3,y+1),f'{row:03d} {cam} @{t}',fill='white')
    sh.save(DIR/f'd{row:03d}.jpg',quality=91)
    return row

if __name__=='__main__':
    eps=load()
    (DIR/'episodes.json').write_text(json.dumps(eps,ensure_ascii=False))
    if len(sys.argv)==1:
        rows=list(enumerate(eps))
        with ProcessPoolExecutor(max_workers=5) as pool:
            for i in pool.map(page,[(i,rows[i*ROWS:(i+1)*ROWS]) for i in range(PAGES)]):
                print(f'{i:02d}',flush=True)
    else:
        windows=[]
        for x in sys.argv[1:]:
            a,b=x.split(':')
            i=int(a)
            windows.append((i,eps[i],[int(v) for v in b.split(',')]))
        with ProcessPoolExecutor(max_workers=5) as pool:
            for i in pool.map(dense,windows):
                print(i,flush=True)
