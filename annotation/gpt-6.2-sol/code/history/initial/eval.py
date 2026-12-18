from full import *

def eval_job(pair):
    e,path=pair
    ep=validate_meta(path)
    with np.load(path.parent/'objstate.npz') as data:
        obj=Episode(ep,data)
        DETECTORS[ep['task']](obj)
        events,evidence=obj.output()
    return e,events,evidence

if __name__=='__main__':
    sampled=read(OLD)['episodes']
    paths={id_for(p):p for p in ROOT.glob('data/farm_clean_r1/*/selector*/layout*/episode.json')}
    with ProcessPoolExecutor(max_workers=10) as pool:
        out=list(pool.map(eval_job,[(e,paths[e['id']]) for e in sampled],chunksize=2))
    (TMP/'eval.json').write_text(json.dumps(out,ensure_ascii=False))
    for t in TASKS:
        group=[(e,a,v) for e,a,v in out if e['task']==t]
        tp=sum(bool(e['events']) and bool(a) for e,a,v in group)
        fp=sum(not e['events'] and bool(a) for e,a,v in group)
        fn=sum(bool(e['events']) and not a for e,a,v in group)
        within=sum(any(abs(m['a']-c['a'])<=25 for m in e['events'] for c in a) for e,a,v in group)
        print(t,len(group),tp,fp,fn,within)
        for e,a,v in group:
            if e['events'] or a:
                print(e['id'].split('_s')[-1],e['success'],e['events'],a,[(k['object'],k['confidence']) for k in v])
