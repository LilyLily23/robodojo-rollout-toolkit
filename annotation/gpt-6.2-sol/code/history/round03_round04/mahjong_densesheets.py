from mahjong_review import *
import sys
pairs=[(int(tok.split(':')[0]),list(map(int,tok.split(':')[1].split(',')))) for tok in sys.argv[1:]]
def row(rec):
    i,frames=rec
    e=eps[i]
    w,h=140,72
    imgs={cam:detail_decode(e,cam,set(frames)) for cam in VIEWS}
    tile=Image.new('RGB',(w*len(frames),3*h+30),'#17242b')
    d=ImageDraw.Draw(tile)
    d.text((3,1),f'{i:03d} {e["id"]}',fill='white')
    for j,t in enumerate(frames):
        d.text((j*w+3,17),str(t),fill='white')
        for c,cam in enumerate(VIEWS):
            im=imgs[cam][t]
            if cam!='head':
                iw,ih=im.size
                im=im.crop((0,int(ih*.25),iw,int(ih*.89)))
            tile.paste(im.resize((w,h)),(j*w,30+c*h))
    return i,tile

with ProcessPoolExecutor(max_workers=4) as pool:
  imgs=list(pool.map(row,pairs))
for st in range(0,len(imgs),4):
  slice=imgs[st:st+4]
  sh=Image.new('RGB',(max(im.width for _,im in slice),sum(im.height for _,im in slice)),'#17242b')
  y=0
  for r,im in slice:
      sh.paste(im,(0,y))
      y+=im.height
  sh.save(DIR/f'dense_{slice[0][0]:03d}.jpg',quality=92)
