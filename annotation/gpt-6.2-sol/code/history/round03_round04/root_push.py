from audit import *
from push_check import incomplete_push

cases = {
    3: [(0,1),(0,8),(0,21),(0,26),(0,37),(0,52),(1,2),(1,21)],
    4: [(0,11),(0,12),(0,13),(0,15),(0,24),(0,25),(0,44),(1,1)],
}

def collect(e):
    with np.load((ROOT/e['videos']['head']).parent/'objstate.npz') as state:
        candidate = incomplete_push(Episode(e,state))
    e['audit']=str(e['round'])+f"{e['selector']}{e['layout']:02}"
    centers = ([206,230] if candidate and candidate['a']<193 else [217,237])
    return e,candidate,detail((e,centers))

if __name__=='__main__':
    eps=[e for e in map(json.loads,(TMP/'stages.jsonl').open()) if e['task']=='make_kong' and (e['selector'],e['layout']) in cases[e['round']]]
    eps.sort(key=lambda e:(e['round'],e['selector'],e['layout']))
    with ProcessPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(collect,eps))
    pages([r for _,_,rs in results for r in rs],'rootpush',4,col=2)
    for e,c,_ in results: print(e['audit'],e['id'],c,e['events'])
