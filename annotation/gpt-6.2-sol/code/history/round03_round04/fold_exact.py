from fold_visual import *
from audit import pages

CASES = {
 (3,2,18):(255,263), (4,0,48):(254,262), (4,1,40):(251,259),
 (4,2,7):(251,259), (4,2,39):(253,261), (4,0,31):(279,287),
 (3,0,29):(455,463), (3,1,26):(482,490),
}
def detail_one(ep):
    key=(ep['round'],ep['selector'],ep['layout'])
    frames=list(range(CASES[key][0],CASES[key][1]+1))
    cams=('head','left_wrist','right_wrist')
    ims=[decode(ep,c,set(frames)) for c in cams]
    w,h=107,83
    out=Image.new('RGB',(w*len(frames),h*3+27),'#17242b')
    d=ImageDraw.Draw(out)
    d.text((2,1),ep['id'],fill='white')
    for j,f in enumerate(frames):
        d.text((2+j*w,13),str(f),fill='white')
        for i,cam_l in enumerate(ims):
            out.paste(cam_l[f].resize((w,h)),(j*w,27+i*h))
    return out
if __name__=='__main__':
    eps=[e for e in EPISODES if (e['round'],e['selector'],e['layout']) in CASES]
    with ProcessPoolExecutor(max_workers=6) as pool:
        pages(list(pool.map(detail_one,eps)),'fold_exact',4)
