import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
sys.path.insert(1,'/tmp/sim-ab-raw')
from audit import ROOT,decode,Image,ImageDraw,np
TMP=Path('/tmp/sim-ab-r12-visual')
D=TMP/'bowls_review'
D.mkdir(exist_ok=True)
E=sorted((e for e in map(json.loads,(TMP/'stages.jsonl').open()) if e['task']=='stack_bowls'),key=lambda e:(e['round'],e['selector'],e['layout']))
P=12
W,H=94,51
def row(pair):
 k,e=pair
 fs=set(np.linspace(0,e["frames"]-1,10,dtype=int).tolist())
 aa=[p['a'] for p in e['events']]
 bb=[p['b'] for p in e['events'] if 'b' in p]
 hh=[p['frame'] for p in e['hints'] if p.get('source')=='subgoal_screen']
 fs=sorted(fs.union(aa[:2],bb[:1],hh[:1]))
 im=decode(e,'head',set(fs))
 out=Image.new('RGB',(14*W,H+23),'#19252a')
 d=ImageDraw.Draw(out)
 d.text((3,0),f"{k:03} {e['round']}/{e['selector']}/{e['layout']} {'PASS' if e['success'] else 'FAIL'} A{aa} B{bb} H{hh}",fill='white')
 for i,f in enumerate(fs):
  out.paste(im[f].resize((W,H)),(i*W,12))
  d.text((i*W+1,H+10),str(f),fill='#ffaf79' if f in aa else '#77e4d3' if f in bb else '#ffdf87' if f in hh else 'white')
 return out,fs
def pages():
 (D/'episodes.json').write_text(json.dumps(E))
 with ProcessPoolExecutor(max_workers=5) as pool:
  for k in range(0,len(E),P):
   rows=list(pool.map(row,enumerate(E[k:k+P],k)))
   pic=Image.new('RGB',(14*W,(H+23)*len(rows)),'#19252a')
   for j,(out,fs) in enumerate(rows):pic.paste(out,(0,j*(H+23)))
   pic.save(D/f'{k//P:02}.tmp',format='JPEG',quality=88)
   (D/f'{k//P:02}.tmp').replace(D/f'{k//P:02}.jpg')
   (D/f'{k//P:02}.json').write_text(json.dumps({str(k+j): fs for j,(_,fs) in enumerate(rows)}))
if __name__=='__main__':
 assert len(E)==330
 pages()
