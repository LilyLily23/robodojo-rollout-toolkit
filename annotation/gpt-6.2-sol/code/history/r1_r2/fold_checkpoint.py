import json,sys
from pathlib import Path
p=Path(__file__).parent
dest=p/'visual_fold.jsonl'
rows={}
if dest.exists():
    rows={r['id']:r for r in map(json.loads,dest.read_text().splitlines())}
for i in map(int,sys.argv[1:]):
    for episode in json.loads((p/'fold_sheets'/f'{i:02d}.json').read_text()):
        row={'id':episode['id'],'coverage':'head_overview','head_frames':episode['frames']}
        rows.setdefault(row['id'],row)
tmp=dest.with_suffix('.tmp')
tmp.write_text(''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in rows.values()))
tmp.replace(dest)
print(len(rows))
