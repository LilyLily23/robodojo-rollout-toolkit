import csv
import json
import re
from collections import Counter
from pathlib import Path
import sys

from full import ROOT,TMP
from combine_visual import HTML_FILE,JSON_FILE,QUEUE_FILE

def verify(out):
    page=(out/HTML_FILE).read_text()
    data_text, script=re.findall(r'<script[^>]*>(.*?)</script>',page,re.S)
    dataset=json.loads((out/JSON_FILE).read_text())
    embed=json.loads(data_text)
    ejson=dataset['episodes']
    assert len(ejson)==len(embed['episodes'])==2040
    assert len({ep['id'] for ep in ejson})==2040
    assert Counter(ep['round'] for ep in ejson)=={1:1020,2:1020}
    assert all(ep['frame_review']['coverage'] in ('head_overview','three_view_dense') for ep in ejson)
    assert all(len(ep['frame_review']['head_frames']) >= 9 for ep in ejson)
    assert all(ep['frame_review']['head_frames'][0] == 0 and
               ep['frame_review']['head_frames'][-1] == ep['frames'] - 1 for ep in ejson)
    head_frame_total = sum(len(ep['frame_review']['head_frames']) for ep in ejson)
    print('head frames', head_frame_total)
    assert all(all(web[k]==v for k,v in e.items()) for web,e in zip(embed['episodes'],ejson,strict=True))
    assert len({v for e in embed['episodes'] for v in e['videos'].values()})==6120
    assert all((ROOT/v).is_file() for e in embed['episodes'] for v in e['videos'].values())
    assert all(0<=p['a']<e['frames'] and ('b' not in p or p['a']<p['b']<e['frames']) for e in ejson for p in e['events'])
    expected={ep['id'] for ep in ejson if ep['status']=='pending'}
    with (out/QUEUE_FILE).open() as f:
        actual=[row['id'] for row in csv.DictReader(f,delimiter='\t')]
    assert len(actual)==len(expected) and set(actual)==expected
    assert "已查看画面" in script and "record.frame_review=item.frame_review" in script
    (TMP/'embedded.json').write_text(data_text)
    (TMP/'ui.js').write_text(script)
    print(Counter(ep['status'] for ep in ejson), Counter(ep['frame_review']['coverage'] for ep in ejson))

if __name__=='__main__':
    verify(Path(sys.argv[1]))
