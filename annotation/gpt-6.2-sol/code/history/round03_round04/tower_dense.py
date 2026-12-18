from tower_review import *
from functools import partial
targets = {
    4:[488,504,520,536,552,568],
    28:[292,304,316,328,340,352],
    34:[646,663,680,697,714,731],
    53:[480,496,512,528,544,560],
    61:[480,496,512,528,544,560],
    68:[275,291,307,323,339,355],
    97:[492,508,524,540,556,572,682,698,714,730,746,762],
    109:[492,508,524,540,556,572,679,695,711,727,743,759],
    114:[492,508,524,540,556,572],
    118:[548,560,572,584,596,608],
    139:[492,508,524,540,556,572],
    145:[598,615,632,649,666,683],
    156:[480,496,512,528,544,560],
    193:[279,296,313,330,347,364],
    203:[480,496,512,528,544,560,702,718,734,750,766,782],
    210:[480,496,512,528,544,560],
    217:[480,496,512,528,544,560],
    226:[276,292,308,324,340,356],
    241:[480,496,512,528,544,560],
    265:[480,496,512,528,544,560],
    270:[693,705,717,729,741,753],
    305:[665,677,689,701,713,725],
    308:[753,770,787,804,821,838],
    321:[275,291,307,323,339,355],
}
def strip(item):
    idx, frames = item
    e=episodes[idx]
    wanted=set(frames)
    ib={cam:decode(e,cam,wanted) for cam in VIEWS}
    w,h=111,72
    im=Image.new('RGB',(w*6,h*3+25),'#17242b')
    d=ImageDraw.Draw(im)
    d.text((3,0),f"{e['audit']} {e['id']}",fill='white')
    for col,p in enumerate(frames):
        d.text((w*col+2,12),str(p),fill='white')
        for k,cam in enumerate(VIEWS):
            im.paste(ib[cam][p].resize((w,h)),(col*w,25+k*h))
    return im

def draw(targets,prefix='detail'):
    args=[(i, xs[j:j+6]) for i,xs in targets.items() for j in range(0,len(xs),6)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(strip,args))
        for i in range(0,len(rows),6):
            sel=rows[i:i+6]
            w,h=sel[0].size
            page=Image.new('RGB',(w*2,h*((len(sel)+1)//2)),'#17242b')
            for j,im in enumerate(sel):
                page.paste(im,((j%2)*w,(j//2)*h))
            page.save(directory/f'{prefix}{i//6}.jpg',quality=92)
if __name__=='__main__':
    draw(targets)
