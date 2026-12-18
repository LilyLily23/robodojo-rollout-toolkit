from full import *
from PIL import Image,ImageDraw
from collections import defaultdict
from random import Random
from itertools import chain

def sample(eps):
    groups=defaultdict(list)
    for e in eps:groups[(e['task'],e['round'])].append(e)
    rng=Random(3412026)
    out=[]
    for (task,r),xs in sorted(groups.items()):
        pool=xs.copy()
        rng.shuffle(pool)
        chosen=[]
        tests=[(lambda e:any(q.get('source')=='subgoal_screen' for q in e['hints']) and not e['events'],2),
               (lambda e:any(q.get('source')=='subgoal_screen' for q in e['hints']) and e['events'],2),
               (lambda e:any('b' in p for p in e['events']),2),
               (lambda e:bool(e['events']),2),
               (lambda e:e['success'] and not e['events'],1),
               (lambda e:not e['success'] and not e['events'],1)]
        for test,k in tests:
            chosen.extend([e for e in pool if e not in chosen and test(e)][:k])
        chosen+= [e for e in pool if e not in chosen][:10-len(chosen)]
        for k,e in enumerate(chosen,1):out.append(dict(e,audit=f'{r}{list(TASKS).index(task)+1}{k:02d}'))
    return out

def decode(ep,cam,points):
    images={}
    with av.open(str(ROOT/ep['videos'][cam])) as c:
        for i,f in enumerate(c.decode(video=0)):
            if i in points:
                im=f.to_image()
                w,h=im.size
                if cam=='head':
                    box=(.29,.26,.72,.58) if ep['task']=='pour_liquid_into_cup' else (.07,.29,.93,.83)
                    im=im.crop((int(w*box[0]),int(h*box[1]),int(w*box[2]),int(h*box[3])))
                images[i]=im
                if len(images)==len(points):break
    assert images.keys()==points,(ep['id'],cam)
    return images

def broad(ep):
    n=ep['frames']
    regular=np.linspace(0,n-1,12,dtype=int).tolist()
    h=[q['frame'] for q in ep['hints'] if q.get('source')=='subgoal_screen'][:1]
    a=[ev['a'] for ev in ep['events'][:2]]
    b=[ev['b'] for ev in ep['events'] if 'b' in ev][:1]
    wanted=sorted(set(regular+h+a+b))
    im=decode(ep,'head',set(wanted))
    w,h=103,80
    row=Image.new('RGB',(16*w,h+31),'#17242b')
    d=ImageDraw.Draw(row)
    d.text((3,1),f"{ep['audit']} {ep['id']} {'PASS' if ep['success'] else 'FAIL'} {ep['events']}",fill='white')
    for j,p in enumerate(wanted):
        row.paste(im[p].resize((w,h)),(j*w,15))
        color='#ffb774' if p in a else '#8febdf' if p in b else 'white'
        d.text((j*w+2,h+16),str(p),fill=color)
    return row

def pages(rows,name,per,col=1):
    for i in range(0,len(rows),per):
        subset=rows[i:i+per]; w,h=subset[0].size
        page=Image.new('RGB',(w*col,h*((len(subset)+col-1)//col)),'#17242b')
        for j,im in enumerate(subset):page.paste(im,((j%col)*w,(j//col)*h))
        page.save(TMP/f'{name}_{i//per}.jpg',quality=91)

def detail(item):
    ep,centers=item
    n=ep['frames']
    offsets=[-8,-4,0,4,8,16]
    wanted={max(0,min(n-1,c+d)) for c in centers for d in offsets}
    ib={cam:decode(ep,cam,wanted) for cam in VIEWS}
    h,w=83,108
    rows=[]
    for c in centers:
        row=Image.new('RGB',(w*6,h*3+25),'#17242b')
        d=ImageDraw.Draw(row)
        d.text((2,1),f"{ep['audit']}  {ep['id']}  @ {c}",fill='white')
        for j,p in enumerate([max(0,min(n-1,c+d)) for d in offsets]):
            d.text((j*w+2,13),str(p),fill='white')
            for k,cam in enumerate(VIEWS):row.paste(ib[cam][p].resize((w,h)),(j*w,25+k*h))
        rows.append(row)
    return rows

if __name__=='__main__':
    import sys
    with ProcessPoolExecutor(max_workers=12) as pool:
        if len(sys.argv)==1:
            eps=[json.loads(l) for l in (TMP/'stages.jsonl').open()]
            work=sample(eps)
            (TMP/'audit_sample.json').write_text(json.dumps(work,ensure_ascii=False))
            for i,t in enumerate(TASKS,1):
                rows=list(pool.map(broad,[e for e in work if e['task']==t]))
                pages(rows,f'overview{i}',5)
        else:
            work=read(TMP/'audit_sample.json')
            targets=read(TMP/'targets.json')
            for i,t in enumerate(TASKS,1):
                items=[(e,targets[e['audit']]) for e in work if e['task']==t and e['audit'] in targets]
                rows=list(chain.from_iterable(pool.map(detail,items)))
                if rows:pages(rows,f'detail{i}',6,col=2)
