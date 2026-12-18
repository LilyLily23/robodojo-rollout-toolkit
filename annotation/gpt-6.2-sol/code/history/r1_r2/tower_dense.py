from tower_review import *
from functools import partial
targets = {22: [272, 292, 312, 332, 352, 372, 440, 460, 480, 500, 520, 540], 24: [478, 490, 502, 514, 526, 538], 35: [480, 492, 504, 516, 528, 540, 660, 675, 690, 705, 720, 735], 38: [486, 500, 514, 528, 542, 556], 97: [486, 500, 514, 528, 542, 556, 662, 680, 698, 716, 734, 752], 103: [478, 490, 502, 514, 526, 538, 686, 702, 718, 734, 750, 766], 109: [478, 490, 502, 514, 526, 538, 566, 582, 598, 614, 630, 646], 122: [478, 490, 502, 514, 526, 538], 132: [480, 492, 504, 516, 528, 540], 151: [480, 492, 504, 516, 528, 540], 159: [480, 492, 504, 516, 528, 540, 669, 685, 701, 717, 733, 749], 161: [480, 492, 504, 516, 528, 540], 169: [480, 492, 504, 516, 528, 540], 190: [480, 492, 504, 516, 528, 540], 192: [480, 492, 504, 516, 528, 540], 200: [480, 492, 504, 516, 528, 540, 660, 675, 690, 705, 720, 735], 209: [480, 492, 504, 516, 528, 540], 226: [280, 296, 312, 328, 344, 360, 486, 500, 514, 528, 542, 556], 227: [480, 492, 504, 516, 528, 540], 231: [480, 492, 504, 516, 528, 540], 238: [480, 492, 504, 516, 528, 540, 660, 675, 690, 705, 720, 735], 256: [275, 285, 295, 305, 315, 325, 475, 490, 505, 520, 535, 550], 285: [480, 492, 504, 516, 528, 540, 660, 675, 690, 705, 720, 735], 297: [0, 100, 225, 475, 705, 1070], 320: [480, 492, 504, 516, 528, 540], 321: [480, 492, 504, 516, 528, 540]}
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
