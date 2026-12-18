import random
from collections import defaultdict
from PIL import Image, ImageDraw
from full import *

def draw(ep):
    n=ep['frames']
    grid=np.linspace(0,n-1,9,dtype=int).tolist()
    events=ep['events']
    focused=set()
    for z in events[:2]:
        for p in z.values():
            focused.update(max(0,min(n-1,p+d)) for d in (-7,0,9))
    wanted=sorted(focused.union(grid))
    frames={}
    with av.open(str(ROOT/ep['videos']['head'])) as c:
        for i,f in enumerate(c.decode(video=0)):
            if i in wanted:
                im=f.to_image()
                w,h=im.size
                if ep['task']=='pour_liquid_into_cup':
                    im=im.crop((int(w*.27),int(h*.27),int(w*.73),int(h*.59)))
                else:
                    im=im.crop((int(w*.045),int(h*.27),int(w*.955),int(h*.83)))
                frames[i]=im
                if len(frames)==len(wanted):break
    w=99
    h=72
    pad=30
    slide=Image.new('RGB',(21*w,h+pad),'#101d27')
    d=ImageDraw.Draw(slide)
    d.text((5,1),f"{ep['id']}  {'PASS' if ep['success'] else 'FAIL'}  {ep['status']}  {events}",fill='white')
    markers={p:k for ev in events for k,p in ev.items()}
    for j,number in enumerate(wanted):
        slide.paste(frames[number].resize((w,h),Image.Resampling.LANCZOS),(j*w,15))
        d.text((j*w+3,h+16),f'{markers.get(number,"")}{number}',fill='orange' if number in markers else 'white')
    return slide

def candidates(eps):
    groups=defaultdict(list)
    rng=random.Random(20261202)
    for e in eps:
        if e['method'] in ('video_frame_review','pilot_reused'):continue
        groups[(e['round'],e['task'])].append(e)
    if not (TMP/'audit_sample.json').exists():
        out={}
        for key,pool in groups.items():
            def pick(xs,n): return rng.sample(xs,min(n,len(xs)))
            pop=pick([p for p in pool if p['events'] and any('b' in v for v in p['events'])],2)
            pop+=pick([p for p in pool if p['events'] and not any('b' in v for v in p['events'])],2)
            pop+=pick([p for p in pool if not p['success'] and not p['events']],3)
            pop+=pick([p for p in pool if p['success'] and not p['events']],1)
            out[f'{key[0]}_{key[1]}']=pop
        broken=next(e for e in eps if e['method']=='needs_video_review')
        out['1_pour_liquid_into_cup'].append(broken)
        (TMP/'audit_sample.json').write_text(json.dumps(out,ensure_ascii=False))
        return out
    return read(TMP/'audit_sample.json')

if __name__=='__main__':
    eps=[json.loads(line) for line in (TMP/'batch.jsonl').open()]
    assert len(eps)==2040
    sample=candidates(eps)
    with ProcessPoolExecutor(max_workers=12) as pool:
        for key,rows in sample.items():
            imgs=list(pool.map(draw,rows))
            out=Image.new('RGB',(imgs[0].width,imgs[0].height*len(imgs)))
            for i,img in enumerate(imgs):out.paste(img,(0,i*img.height))
            out.save(TMP/f'audit_{key}.jpg',quality=91)
