import sys
from tower_review import episodes, directory, TMP, json

notes_path = directory/'notes.tsv'
ledger = TMP/'visual_tower.jsonl'
count = int(sys.argv[1])
to_add=[]
closed={}
if notes_path.is_file():
    for line in notes_path.read_text().splitlines():
        if line and not line.startswith('#'):
            tag,coverage,status,points,note=line.split('\t',4)
            entry=dict(coverage=coverage)
            if status!='-': entry['status']=status
            if points!='-':
                entries=[]
                for token in points.split(','):
                    a,*b=map(int,token.split(':'))
                    entries.append({'a':a,**({'b':b[0]} if b else {})})
                entry['events']=entries
            if note: entry['review_notes' if points=='-' else 'notes']=note
            closed[tag]=entry
for e in episodes[:count]:
    rec=dict(id=e['id'], coverage='head_overview')
    rec.update(closed.get(e['audit'],{}))
    to_add.append(json.dumps(rec,ensure_ascii=False))
pending=ledger.with_suffix('.tmp')
pending.write_text('\n'.join(to_add)+'\n')
pending.replace(ledger)
