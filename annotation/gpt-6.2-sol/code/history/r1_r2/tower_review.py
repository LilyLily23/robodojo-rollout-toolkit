import sys
from audit import *
import json,re
TMP=Path('/tmp/sim-ab-r12-visual')
from pathlib import Path

task = 'build_tower'
directory = TMP/'tower_review'
directory.mkdir(exist_ok=True)
episodes = sorted([e for e in json.loads(re.search(r'<script id="dataset" type="application/json">(.*?)</script>',(ROOT/'annotation_ab_r1_r2/event_video_review_r1_r2.html').read_text(),re.S)[1])['episodes'] if e['task']==task],
                  key=lambda e:(e['round'],e['selector'],e['layout']))

for i,e in enumerate(episodes):
    e['audit']=f'T{i:03}'
def tower_overview(ep):
    last=ep['frames']-1
    reg=np.linspace(0,last,10,dtype=int).tolist()
    a=[e['a'] for e in ep['events']]
    b=[e['b'] for e in ep['events'] if 'b' in e]
    hint=[h['frame'] for h in ep['hints'] if h.get('source')=='subgoal_screen']
    frames=sorted(set(reg+a[:2]+b[:1]+hint[:1]))
    images=decode(ep,'head',set(frames))
    w,h=100,62
    row=Image.new('RGB',(14*w,h+23),'#17242b')
    d=ImageDraw.Draw(row)
    d.text((2,0),f"{ep['audit']} {ep['round']}/{ep['selector']}/{ep['layout']} {'P' if ep['success'] else 'F'} a={a} b={b} hint={hint}",fill='white')
    for j,p in enumerate(frames):
        row.paste(images[p].resize((w,h)),(j*w,12))
        color='#ff9a58' if p in a else '#7decdc' if p in b else '#e6cc69' if p in hint else 'white'
        d.text((j*w+2,h+11),str(p),fill=color)
    return row
def overview():
    with ProcessPoolExecutor(max_workers=5) as pool:
        for k in range(0,len(episodes),12):
            page=Image.new('RGB',(1400,85*12),'#17242b')
            for j,image in enumerate(pool.map(tower_overview, episodes[k:k+12])):
                page.paste(image,(0,85*j))
            f=directory/f'{k//12:02}.jpg'
            page.save(f,quality=91)
    (directory/'episodes.json').write_text(json.dumps(episodes))
if __name__=='__main__':
    overview()
