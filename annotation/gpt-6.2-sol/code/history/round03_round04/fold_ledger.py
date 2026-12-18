import json,sys
from pathlib import Path
p = Path(__file__).parent
name = p/'visual_fold.jsonl'
old = {x['id']:x for x in map(json.loads,name.open())} if name.exists() else {}
for i in map(int,sys.argv[1:]):
    for ep in json.loads((p/'fold_visual'/f'{i:02d}.json').read_text()):
        entry={'id':ep['id'],'coverage':'head_overview','review_head_frames':ep['frames']}
        old.setdefault(ep['id'],entry)
tmp=name.with_suffix('.tmp')
tmp.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in old.values()))
tmp.replace(name)
print(len(old))
