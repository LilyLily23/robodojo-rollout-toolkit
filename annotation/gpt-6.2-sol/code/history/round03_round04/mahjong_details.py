import json
from pathlib import Path

path=Path('/tmp/sim-ab-raw/mahjong_review')
out={}
for line in (path/'detail_events.tsv').read_text().splitlines():
    idx, frames, notes=line.split('\t')
    events=[]
    for fr in frames.split(',') if frames!='-' else []:
        slots=list(map(int,fr.split(':')))
        events.append({'a':slots[0],**({'b':slots[1]} if len(slots)>1 else {})})
    
    status = 'labeled' if int(idx) in {8,20,52,72,98,149,203,206,212,254,256,283,307,345} else 'pending'
    record={'status':status,'coverage':'three_view_dense','review_notes':notes}
    if events: record['events']=events
    out[idx]=record
(path/'detailrows.json').write_text(json.dumps(out,ensure_ascii=False))
