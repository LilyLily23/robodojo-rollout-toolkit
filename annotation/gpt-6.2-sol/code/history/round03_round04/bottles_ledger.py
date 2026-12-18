import json, sys
from pathlib import Path
D=Path('/tmp/sim-ab-raw')
eps=json.loads((D/'bottle_overviews'/'eps.json').read_text())
p=D/'visual_bottles.jsonl'
byid={}
if p.is_file():
    byid={x['id']:x for x in map(json.loads,p.open())}
phase=sys.argv[1]
if phase=='pages':
    for v in map(int,sys.argv[2:]):
        for ep in eps[12*v:12*v+12]:
            byid.setdefault(ep['id'],{'id':ep['id'],'coverage':'head_overview'})
elif phase=='detail':
    for line in sys.stdin:
        code, status, point_text, notes=line.rstrip('\n').split('\t')
        ep=eps[int(code)]
        review=byid[ep['id']]
        review['coverage']='three_view_dense'
        review['notes']=notes
        if status!='-':review['status']=status
        if point_text!='-':
            review['events']=[]
            for item in filter(None,point_text.split(',')):
                a,*b=map(int,item.split(':'))
                review['events'].append({'a':a, **({'b':b[0]} if b else {})})
elif phase=='flag':
    for line in sys.stdin:
        code,notes=line.rstrip('\n').split('\t')
        ep=eps[int(code)]
        review=byid[ep['id']]
        review['notes']=notes
        review['status']='pending'
assert len(byid)<=330
tmp=p.with_suffix('.tmp')
tmp.write_text(''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in byid.values()))
tmp.replace(p)
print('ledger',len(byid))
