import json
import sys
from pathlib import Path
import numpy as np
root=Path(__file__).parent
eps=json.loads((root/'pour_review/episodes.json').read_text())
def frames(e):
    a=[p['a'] for p in e['events'][:2]]
    b=[p['b'] for p in e['events'] if 'b' in p][:1]
    return sorted(set(np.linspace(0,e['frames']-1,10,dtype=int).tolist()+a+b))
def write(last, updates):
    rows=[]
    for i,e in enumerate(eps[:last]):
        row={'id':e['id'],'coverage':'head_overview','head_frames':frames(e)}
        row.update(updates.get(i,{}))
        rows.append(row)
    p=root/'visual_pour.jsonl'
    tmp=p.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    tmp.replace(p)
if __name__=='__main__':
    write(int(sys.argv[1]),{})
