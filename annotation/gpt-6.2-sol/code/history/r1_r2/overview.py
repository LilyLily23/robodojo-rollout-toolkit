import argparse
from audit import *

PHASES = {'make_kong': [0,48,102,145,175,214,237,275,313,352,381,440],
          'fold_clothes':[0,104,192,246,284,327,398,460]}

def frames(ep):
    last = ep['frames'] - 1
    regular = np.linspace(0,last,10,dtype=int).tolist()
    first=[p['a'] for p in ep['events']][:2]
    resumes=[p['b'] for p in ep['events'] if 'b' in p][:1]
    hints=[p['frame'] for p in ep['hints'] if p.get('source')=='subgoal_screen'][:1]
    if ep['task']=='make_kong':
        regular=sorted(set([min(last,p) for p in PHASES['make_kong']]+[last]))
        while len(regular)<12:
            a,b=max(zip(regular,regular[1:]),key=lambda v:v[1]-v[0])
            regular=sorted(regular+[(a+b)//2])
        first,resumes,hints=first[:1],[],[]
    if ep['task']=='fold_clothes':
        if last<400: regular=[0,46,104,137,185,222,246,273,last]
        else: regular=PHASES['fold_clothes']+[last]
    return sorted(set(f for f in regular+first+resumes+hints if 0<=f<=last))

def draw(pair):
    index,ep=pair
    indices=frames(ep)
    imgs=decode(ep,'head',set(indices))
    w,h=90,55
    row=Image.new('RGB',(14*w,h+21),'#17242b')
    d=ImageDraw.Draw(row)
    d.text((3,0),f"{index:03} r{ep['round']}/s{ep['selector']}/l{ep['layout']} {'PASS' if ep['success'] else 'FAIL'} {ep['events']} {ep['status']}",fill='white')
    for j,f in enumerate(indices):
        row.paste(imgs[f].resize((w,h)),(j*w,11))
        d.text((j*w+3,h+10),str(f),fill='white')
    return row,indices

def render(task, page_size):
    dst=TMP/f'overview_{task}'
    dst.mkdir(exist_ok=True)
    episodes=[e for e in map(json.loads,(TMP/'stages.jsonl').open()) if e['task']==task]
    (dst/'episodes.json').write_text(json.dumps(episodes,ensure_ascii=False))
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=iter(pool.map(draw,enumerate(episodes),chunksize=2))
        for start in range(0,len(episodes),page_size):
            subset=[next(rows) for _ in episodes[start:start+page_size]]
            w,h=subset[0][0].size
            sheet=Image.new('RGB',(w,h*len(subset)),'#17242b')
            for i,(row,fs) in enumerate(subset):
                sheet.paste(row,(0,i*h))
            p=dst/f'{start//page_size:02}'
            sheet.save(p.with_suffix('.tmp'),format='JPEG',quality=90)
            p.with_suffix('.tmp').replace(p.with_suffix('.jpg'))
            p.with_suffix('.json').write_text(json.dumps([fs for _,fs in subset]))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task')
    parser.add_argument('--page-size',type=int,default=12)
    args=parser.parse_args()
    render(args.task,args.page_size)
