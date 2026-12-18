from fold_visual import *
import sys

D=BASE/'fold_dense'
D.mkdir(exist_ok=True)
WINDOWS={'hem':[245,250,254,258,262,266,273,283], 'end':[274,277,280,283,286,289,292,295], 'left':[47,54,61,68,75,82,90,104], 'right':[145,151,157,164,172,182,195,215]}
def panels(job):
    ep,window=job
    if window.startswith('~'):
        center=int(window[1:])
        fs=list(range(center-8,center+8,2))
    else:
        fs=WINDOWS[window]
    fs=[min(f,ep['frames']-1) for f in fs]
    ims=[decode(ep,c,set(fs)) for c in ('head','left_wrist','right_wrist')]
    w,h=103,69
    out=Image.new('RGB',(w*len(fs),h*3+28),'#17242b')
    d=ImageDraw.Draw(out)
    d.text((3,1),f"{ep['id']} {window}",fill='white',font=F)
    for j,f in enumerate(fs):
        d.text((2+j*w,14),str(f),fill='white',font=F)
        for i,l in enumerate(ims):
            out.paste(l[f].resize((w,h),Image.Resampling.LANCZOS),(j*w,28+i*h))
    return out
def save(rows,n):
    w,h=rows[0].size
    out=Image.new('RGB',(w*2,h*((len(rows)+1)//2)),'#17242b')
    for k,row in enumerate(rows):
        out.paste(row,((k%2)*w,(k//2)*h))
    out.save(D/f'{n:02}.jpg',quality=90)
if __name__=='__main__':
    if len(sys.argv)==1:
        jobs=[(e,'hem') for e in EPISODES if e['method']=='state_video_prescreen' and not e['success'] and not e['events']]
        index={(e['round'],e['selector'],e['layout']):e for e in EPISODES}
        jobs +=[(index[k],w) for k,w in [((2,2,31),'left'),((2,2,47),'right'),((2,2,42),'right'),((1,1,5),'left'),((1,1,3),'right'),((1,0,48),'hem'),((2,2,48),'hem'),((1,1,26),'hem'),((1,2,26),'hem')]]
        start=0
    else:
        index={e['id'].removeprefix('clean').replace('_fold_clothes_s','-').replace('_l','-'):e for e in EPISODES}
        jobs=[]
        for arg in sys.argv[1:]:
            key,w=arg.split(':')
            jobs.append((index[key],w))
        start=30
    with ProcessPoolExecutor(max_workers=5) as pool:
       l=list(pool.map(panels,jobs))
    for i in range(0,len(l),6):
       save(l[i:i+6], start+i//6)
