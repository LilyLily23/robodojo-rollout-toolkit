from fold_visual import *
from audit import detail,pages
from itertools import chain
KEYS=[
 (0,29), (0,31), (0,33), (0,48), (1,16), (1,21), (1,39), (1,40), (2,7), (2,18), (2,39), (2,43)]
FRAMES=[227,238,246,252,257,262,272,284,295]
DENSE={(3,0,29): [253],(3,1,21):[270],(3,2,18): [253], (4,0,31):[252], (4,0,48):[254], (4,1,39):[253],(4,1,40):[250],(4,2,7):[253], (4,2,39):[257]}

def ck(input):
    e,j=input; n=e['frames']; fr=[min(f,n-1) for f in FRAMES]; ims=decode(e,'head',set(fr))
    return e,fr,[ims[f].crop((89,0,ims[f].width-92,ims[f].height-20)).resize((111,72)) for f in fr]

if __name__=='__main__':
    inputs=[]; dense=[]
    for k in KEYS:
        for e in EPISODES:
            key=(e['selector'],e['layout']); trip=(e['round'],*key)
            if key == k: inputs.append((e,0))
            if key==k and trip in DENSE: dense.append((dict(e,audit=f'{trip}'),DENSE[trip]))
    with ProcessPoolExecutor(max_workers=6) as p:
        out=list(p.map(ck,inputs))
        for i in range(3):
            compose(50+i,out[8*i:8*(i+1)])
        out=list(chain.from_iterable(p.map(detail,dense)))
        pages(out,'fold_close',6,col=2)
