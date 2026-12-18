import sys
import json
from pathlib import Path
import numpy as np

dir = Path(__file__).parent
destination = dir/'visual_bottles.jsonl'
episodes = json.loads((dir/'bottle_overviews/eps.json').read_text())
review_file = dir/'bottle_updates.json'
updates = json.loads(review_file.read_text()) if review_file.exists() else {}
count = int(sys.argv[1])
rows=[]
for i,ep in enumerate(episodes[:count]):
    primary=np.linspace(0,ep['frames']-1,10,dtype=int).tolist()
    a=[e['a'] for e in ep['events']]
    b=[e['b'] for e in ep['events'] if 'b' in e]
    h=[x['frame'] for x in ep['hints'] if x.get('source')=='subgoal_screen']
    frames=sorted(set(primary+a[:2]+b[:1]+h[:1]))
    row={'id':ep['id'],'coverage':'head_overview','head_frames':frames}
    row.update(updates.get(str(i),{}))
    rows.append(row)
tmp=destination.with_suffix('.tmp')
tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
tmp.replace(destination)
