from full import *
from push_check import incomplete_push

def hints(e):
    t=e.ep['task']
    h=[]
    def put(step,reason):
        if 0<step<e.n:h.append(dict(frame=e.frame(step),reason=reason,source='subgoal_screen'))
    if t=='make_kong':
        c=incomplete_push(e)
        if c and c['stable_end']>=245 and (c['b'] is None or c['b']>=260):
            h.append(dict(frame=c['a'],reason=f"推牌后状态仅有 {c['count']}/3 张同牌面手牌翻开。回看退手及转向备用牌的时刻。",source='subgoal_screen'))
    if t=='build_tower' and e.n>650:
        for j,first_check,stop,threshold,label in [(0,225,345,.799,'底层板'),(7,470,605,.842,'第二层板'),(3,555,652,.875,'棕色顶块')]:
            if e.n<=stop or np.any(e.z[first_check:stop,j]>=threshold):continue
            if j!=0 and np.max(e.z[:first_check,0])<.799:continue
            motion=norm(delta(e.p[:,j],5))
            touched=np.flatnonzero(motion[first_check:stop]>.007)
            point=first_check+int(touched[-1])+5 if len(touched) else stop-18
            put(point,f'该操作阶段结束时{label}仍未达到支撑高度，请核对是否抓空或未放上结构。')
    if t=='fold_clothes':
        for landmark,frame,text in [('left_sleeve',92,'左袖'),('right_sleeve',185,'右袖'),('body_hem',262,'下摆')]:
            if any(x['object']==landmark for x in e.labels):continue
            if not e.success:
                put(frame,f'检查{text}操作结束后是否仍留在折面外，尤其是随夹爪撤离时。')
    if t=='stack_bowls' and not e.success and e.n>=130:
        z=e.z
        for j in range(3):
            if np.max(z[:,j]-z[0,j])>.047:continue
            other=[i for i in range(3) if i!=j]
            gap=norm(e.p[:,j,None,:2]-e.p[:,other,:2]).min(axis=1)
            if np.median(gap[-35:])<.064:continue
            movements=np.flatnonzero(norm(delta(e.p[:,j],6))>.012)
            put(int(movements[-1]) if len(movements) else int(e.n*.65),
                f'碗 {j+1} 到片尾仍在碗摞外。回看曾尝试抓取或定位但没有抬起的片段。')
    if t=='put_bottles_into_dustbin' and not e.success:
        for j in range(e.p.shape[1]):
            if np.median(e.x[-15:,j])<-.45 or any(x['object']==f'bottle_{j+1}' for x in e.labels):continue
            move=np.flatnonzero(norm(delta(e.p[:,j],6))>.018)
            if len(move):put(int(move[-1]),f'瓶 {j+1} 片尾未入桶，回看最后一次搬运或交接退出。')
    if t=='pour_liquid_into_cup' and not e.success and not e.labels:
        lift=e.z[:,0]-e.z[0,0]
        change=norm(delta(e.p[:,0],5))
        a=first((change>.008)&(e.t>12),13,min(130,e.n-1),3)
        if a is not None and np.max(lift[:min(e.n,155)])<.052:
            put(min(a+12,e.n-1),'初次碰到瓶身后未形成稳定抬瓶，回看离开瓶身的时刻。')
        elif e.n>114:
            put(104,'回看对准杯口结束时是否形成有效入杯液流，以及是否有外溢。')
    return h

def one(ep):
    path=ROOT/ep['videos']['head']
    if ep['method']=='needs_video_review':return ep
    with np.load(path.parent/'objstate.npz') as s:
        e=Episode(ep,s)
        e.labels=ep['evidence']
        stage=hints(e)
    ep['hints']=stage+ep['hints']
    if stage and not ep['success']:ep['status']='pending'
    return ep

if __name__=='__main__':
    eps=[json.loads(line) for line in (TMP/'batch.jsonl').open()]
    assert len(eps)==2040
    with ProcessPoolExecutor(max_workers=12) as pool:
        stages=list(pool.map(one,eps,chunksize=8))
    (TMP/'stages.jsonl').write_text(''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in stages))
    from collections import Counter
    print(Counter(e['task'] for e in stages if any(i.get('source')=='subgoal_screen' for i in e['hints'])))
