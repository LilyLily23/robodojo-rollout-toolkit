from bottles_review import *
from sys import argv
E=json.loads((OUT/'eps.json').read_text())
T=Path(__file__).parent/'bottle_details'
T.mkdir(exist_ok=True)
cams=('head','left_wrist','right_wrist')
def panel(task):
    idx,center,span,step=task
    ep=E[idx]
    frames=sorted({max(0,min(ep['frames']-1,center+x)) for x in range(-span,span+1,step)})
    w,h=127,76
    img=Image.new('RGB',(len(frames)*w,h*3+24),'#17242b')
    d=ImageDraw.Draw(img)
    d.text((3,0),f'B{idx:03} {ep["id"]} @{center}',fill='white')
    for row,cam in enumerate(cams):
        by_f={}
        with av.open(str(ROOT/ep['videos'][cam])) as c:
            for k,f in enumerate(c.decode(video=0)):
                if k in frames:
                    im=f.to_image()
                    if cam=='head':
                        iw,ih=im.size
                        im=im.crop((int(iw*.02),int(ih*.24),int(iw*.98),int(ih*.9)))
                    by_f[k]=im.resize((w,h))
                if k>=frames[-1]:break
        assert set(by_f)==set(frames),(ep['id'],cam)
        for j,k in enumerate(frames):
            if row==0:d.text((j*w+3,12),str(k),fill='white')
            img.paste(by_f[k],(j*w,h*row+24))
    return task,img
def output(s,targets,span,step):
    tasks=[(int(code),f,span,step) for code,fs in targets.items() for f in fs]
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows=list(pool.map(panel,tasks))
    for k in range(0,len(rows),4):
        view=rows[k:k+4]
        big=Image.new('RGB',(max(im.width for _,im in view),sum(im.height for _,im in view)),'#17242b')
        for j,(_,im) in enumerate(view):big.paste(im,(0,j*im.height))
        big.save(T/f'{s}_{k//4:02}.jpg',quality=91)
if __name__=='__main__':
    output(argv[1],json.loads(argv[4]),int(argv[2]),int(argv[3]))
