from audit import *
D=TMP/'bottle_overviews'
eps=read(D/'eps.json')
targets={
39:[94,189,245],49:[186,250],54:[147,245,404,503],70:[140,169],
73:[94,615],87:[270,656],123:[432,526],146:[98,279],194:[205,300,399],
242:[148,239,506,616],264:[21,94],281:[111,202],284:[180,261,642],
286:[196,410],304:[0,361,707],311:[96,257,344,547]
}
def row(item):
    e,center=item
    n=e['frames']
    frames=sorted(set(min(n-1,max(0,center+x)) for x in [-10,-5,0,5,10,18]))
    ims={cam:decode(e,cam,set(frames)) for cam in VIEWS}
    w,h=120,83
    im=Image.new('RGB',(6*w,3*h+23),'#17242b')
    d=ImageDraw.Draw(im)
    d.text((3,0),f"{e['audit']} {e['id']} @ {center}",fill='white')
    for col,n in enumerate(frames):
        d.text((col*w+2,11),str(n),fill='white')
        for i,cam in enumerate(VIEWS):
            im.paste(ims[cam][n].resize((w,h)),(col*w,23+i*h))
    return im
if __name__=='__main__':
    jobs=[]
    for code,frames in targets.items():
        for f in frames: jobs.append((dict(eps[code],audit=f'B{code:03}'),f))
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows=list(pool.map(row,jobs))
    pages(rows,'bottles_detail',8,col=2)
