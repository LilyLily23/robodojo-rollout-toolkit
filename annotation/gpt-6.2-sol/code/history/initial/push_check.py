from full import *

def incomplete_push(e):
    if e.p.shape[1]<22:return None
    names=[p.rsplit('_',1)[0] for p in json.loads(str(e.state['rigid_inst_names']))]
    opponent=np.where(e.y[0]>.027)[0]
    discarded=[j for j in opponent if e.up[0,j]<.40 and np.max(e.up[12:min(98,e.n),j])>.78]
    if len(discarded)!=1:return None
    matching=[j for j in range(12) if names[j]==names[discarded[0]]]
    if len(matching)!=3:return None
    face_up=e.up[:,matching]
    turned=face_up>.85
    count=turned.sum(axis=1)
    # A stable partial result must begin during the push phase. A changing
    # count (e.g. 1 then 2) starts a fresh stabilization check.
    for actual in (2,1):
        for start,end in runs((count==actual)&(e.t>=73),35):
            if start>=230:break
            missing=~turned[start+24]
            if not np.all(np.max(face_up[start+10:start+35,missing],axis=0)<.70):continue
            # A tile that was previously face-up can already have its own
            # rebound event. Leave it to the original motion detector.
            if np.any(turned[73:start,missing]):continue
            a=start+23
            b=None
            for c,d in runs((count==3)&(e.t>=a+10),15):
                movement=first(ahead(face_up[:,missing].min(axis=1),6)>.18,max(a+1,c-12),c+1,2)
                b=c if movement is None else movement
                break
            return dict(a=e.frame(a),b=e.frame(b) if b is not None else None,count=actual,
                        stable_start=e.frame(start),stable_end=e.frame(end-1),
                        missing=[j+1 for j,m in zip(matching,missing) if m])
    return None

if __name__=='__main__':
    eps={e['id']:e for e in map(json.loads,(TMP/'batch.jsonl').open()) if e['task']=='make_kong'}
    results=[]
    for p in sorted(ROOT.glob('data/farm_clean_r*/make_kong/selector*/layout*/episode.json')):
        ep=eps[id_for(p)]
        with np.load(p.parent/'objstate.npz') as state:
            candidate=incomplete_push(Episode(ep,state))
        if candidate:results.append(dict(id=ep['id'],success=ep['success'],**candidate))
    (TMP/'push_results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    from collections import Counter
    print(len(eps),len(results),Counter((r['count'],r['success'],r['b'] is not None) for r in results))
    for r in results:print(r)
