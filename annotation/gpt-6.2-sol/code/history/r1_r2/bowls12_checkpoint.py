from bowls12 import *
from collections import Counter
from sys import argv
first=int(argv[1]); last=int(argv[2])
path=TMP/'visual_bowls.jsonl'
with path.open('a' if first else 'w') as f:
 for j in range(first,last+1):
  frames=json.loads((D/f'{j:02}.json').read_text())
  for i,fs in frames.items():
   e=E[int(i)]
   row=dict(id=e['id'],coverage='head_overview',head_frames=fs)
   print(json.dumps(row,ensure_ascii=False),file=f)
