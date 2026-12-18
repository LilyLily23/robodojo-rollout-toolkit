from audit import *
from root_push import cases
rough={
'3001':217,'3008':222,'3021':217,'3026':217,'3037':230,'3052':230,'3102':222,'3121':222,
'4011':230,'4012':222,'4013':217,'4015':230,'4024':217,'4025':186,'4044':217,'4101':217}
def collect(ep):
    code=ep['audit']
    c=rough[code]
    points=list(range(c-5,c+4))
    if code=='4025':
        points=[153,158,163,168,173,178,183,188,193]
    n=len(points)
    w,h=140,77
    row=Image.new('RGB',(n*w,3*h+29),'#121f26')
    draw=ImageDraw.Draw(row)
    draw.text((4,1),ep['id'],fill='white')
    for i,camera in enumerate(VIEWS):
        by_frame=decode(ep,camera,set(points))
        for j,p in enumerate(points):
            if i==0:draw.text((w*j+3,14),str(p),fill='white')
            row.paste(by_frame[p].resize((w,h)),(w*j,28+i*h))
    return row
eps=[]
for ep in map(json.loads,(TMP/'stages.jsonl').open()):
    code=str(ep['round'])+f"{ep['selector']}{ep['layout']:02}"
    if ep['task']=='make_kong' and code in rough:eps.append(dict(ep,audit=code))
eps.sort(key=lambda e:e['audit'])
with ProcessPoolExecutor(max_workers=5) as pool: pages(list(pool.map(collect,eps)),'rootfine',4)
