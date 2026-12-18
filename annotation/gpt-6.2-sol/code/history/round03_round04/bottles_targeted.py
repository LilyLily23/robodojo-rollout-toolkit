from bottles_detail import *
targets={39:[90],54:[150,244],73:[94,613],87:[273,658],146:[94,284],194:[303,395],242:[144,501],264:[91],281:[116,201],284:[184,642],286:[199,510],311:[94,347]}
def tight(item):
    e,f=item
    n=e['frames']
    fs=list(range(max(0,f-3),min(n,f+4)))
    a={c:decode(e,c,set(fs)) for c in VIEWS}
    w,h=96,66
    im=Image.new('RGB',(7*w,3*h+23),'#17242b')
    d=ImageDraw.Draw(im)
    d.text((3,0),f"{e['audit']} {e['id']} @ {f}",fill='white')
    for j,t in enumerate(fs):
        d.text((w*j+2,11),str(t),fill='white')
        for i,c in enumerate(VIEWS):
            im.paste(a[c][t].resize((w,h)),(j*w,23+i*h))
    return im
with ProcessPoolExecutor(max_workers=5) as pool:
    rows=list(pool.map(tight,[(dict(eps[i],audit=f'B{i:03}'),f) for i,fs in targets.items() for f in fs]))
pages(rows,'bottles_tight',8,col=2)
