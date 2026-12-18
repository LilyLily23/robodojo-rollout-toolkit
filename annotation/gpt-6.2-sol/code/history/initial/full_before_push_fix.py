import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import BadZipFile

import av
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.spatial.transform import Rotation

ROOT = Path('/media/star/Work/Sim/delivery_20261201')
TMP = Path('/tmp/sim-ab-full')
ASSETS = ROOT.parent/'projects/RoboDojo/Assets_hf/Assets/Object/RoboDojo/Garment/Top_Long'
OLD = ROOT/'annotation_ab_r1_50/event_points_ab_r1.json'
VIEWS = ('head', 'left_wrist', 'right_wrist')
TASKS = {
    'build_tower': {'name':'搭塔','instruction':'用木块和木板搭塔。'},
    'fold_clothes': {'name':'折衣','instruction':'把衣服整齐折好。'},
    'make_kong': {'name':'麻将做杠','instruction':'等对手打牌后，用相同牌面的手牌做杠。'},
    'pour_liquid_into_cup': {'name':'倒液','instruction':'把瓶里的液体倒进杯里。'},
    'put_bottles_into_dustbin': {'name':'丢瓶','instruction':'捡起瓶子扔进垃圾桶，必要时双手交接。'},
    'stack_bowls': {'name':'叠碗','instruction':'把三只碗叠在一起。'},
}

def read(path):
    return json.loads(path.read_text())

def runs(mask, minimum=1):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return [(int(a), int(b)) for a,b in zip(edges[::2],edges[1::2]) if b-a>=minimum]

def first(mask, start, stop=None, stable=1):
    return next((max(a,start) for a,b in runs(mask,stable) if b-max(a,start)>=stable and (stop is None or max(a,start)<stop)),None)

def prior(mask, stop, after=0):
    idx=np.flatnonzero(mask[max(0,after):stop+1])
    return int(idx[-1]+max(0,after)) if len(idx) else None

def delta(series, span=5):
    return series-series[np.maximum(np.arange(len(series))-span,0)]

def ahead(series, span=5):
    return series[np.minimum(np.arange(len(series))+span,len(series)-1)]-series

def norm(points):
    return np.linalg.norm(points,axis=-1)

def start_motion(mask, anchor, lookback, hold=2):
    """Last short run around the evidence threshold, with a bounded lookback."""
    choices=[a for a,b in runs(mask,hold) if a<=anchor and b>anchor-3]
    return max(max(0,anchor-lookback),choices[-1]) if choices else anchor

class Episode:
    def __init__(self, ep, state):
        self.ep=ep
        self.state=state
        self.success=ep['success']
        self.p=state['rigid_pos']
        self.q=state['rigid_quat']
        self.x,self.y,self.z=self.p.transpose(2,0,1)
        self.n=len(self.p)
        self.t=np.arange(self.n)
        self.steps=state['step_idx']
        assert self.n == len(self.steps) and self.n > 1
        self.up=1-2*(self.q[:,:,1]**2+self.q[:,:,2]**2)
        self.y_up=1-2*(self.q[:,:,1]**2+self.q[:,:,3]**2)
        self.speed=norm(delta(self.p,1))
        self.labels=[]

    def add(self, a, b, identity, reason, confidence='high'):
        a=int(a)
        if b is not None and (b<=a or b>=self.n):b=None
        if 1<=a<self.n:
            self.labels.append(dict(a=a,b=None if b is None else int(b),object=identity,reason=reason,confidence=confidence))

    def frame(self, i):
        step=int(self.steps[i])
        return min(self.ep['frames']-1,round((step-1)*(self.ep['frames']-1)/max(1,self.ep['steps']-1)))

    def output(self):
        ordered=sorted(self.labels,key=lambda l:(l['a'],l['confidence']!='high'))
        merged=[]
        same_episode_window={'build_tower':13,'stack_bowls':10,'make_kong':8}.get(self.ep['task'],4)
        for k in ordered:
            # A second attempt at an unresolved subgoal remains part of the first event.
            prior_record=next((q for q in reversed(merged) if q['object']==k['object']),None)
            if prior_record and (prior_record['b'] is None or prior_record['b']+8>k['a']):
                if prior_record['b'] is None and k['b'] is not None:
                    prior_record['b']=k['b']
                continue
            if merged and self.ep['task'] in ('stack_bowls','build_tower'):
                last=merged[-1]
                i,j=(int(q['object'].rsplit('_',1)[1]) for q in (last,k))
                if self.ep['task']=='stack_bowls':i,j=i-1,j-1
                distance=norm(self.p[k['a'],i,:2]-self.p[k['a'],j,:2])
                adjacent=distance < (.13 if self.ep['task']=='stack_bowls' else .19)
                ongoing=last['b'] is None or last['b']>=k['a']
                if ongoing and (k['a']-last['a']<=same_episode_window or (adjacent and k['a']-last['a']<=24)):
                    if last['confidence']=='medium' and k['confidence']=='high':
                        merged[-1]=k
                    continue
            merged.append(k)
        evidence=[]
        events=[]
        for item in merged:
            a=self.frame(item['a'])
            b=None if item['b'] is None else self.frame(item['b'])
            if events and events[-1]['a']==a:continue
            points={'a':a}
            if b is not None and b>a:points['b']=b
            events.append(points)
            evidence.append(dict(item,a=a,b=b))
        return events,evidence

def bottles(e):
    for j in range(e.p.shape[1]):
        z=e.z[:,j]; x=e.x[:,j]; p=e.p[:,j]; up=e.up[:,j]
        # Bin throws cross the far table edge. Keep releases that settle back on the workspace.
        for i,end in runs((z>z[0]+.037)&(x>-.49),7):
            if end>=e.n-12:continue
            next_slice=slice(end+4,min(e.n,end+16))
            descending=(delta(z,3)<-.015)
            dest=np.median(p[next_slice],axis=0)
            if dest[0]<=-.46 or not .747<dest[2]<max(.86,z[0]+.013):continue
            if np.min(x[end:min(end+18,e.n)])<-.48:continue
            anchor=first(descending,max(i,end-16),end+2,2)
            if anchor is None: continue
            if float(np.max(z[i:end])-dest[2])<.05: continue
            rise=bottle_recovery(e,j,end+9,dest[2])
            e.add(anchor,rise,f'bottle_{j+1}','瓶在抬起后快速失去高度并落回桶外桌面')
        if up[0]>.80:
            for i,end in runs((up<.62)&(z<z[0]-.027)&(x>-.46)&(z>.745),14):
                if i<10:continue
                a=start_motion((delta(up,4)<-.055)|(delta(z,4)<-.014),i,12)
                b=bottle_recovery(e,j,i+14,np.median(z[i:min(end,i+15)]))
                e.add(a,b,f'bottle_{j+1}','直立瓶在桌面倾倒，并持续留在桶外')

def bottle_recovery(e,j,start,base):
    z=e.z[:,j]; x=e.x[:,j]
    for i,end in runs((z>base+.038)&(e.t>=start),9):
        begin=max(start,i-10); finish=min(e.n,end+20)
        if np.min(x[begin:finish])<x[i]-.055 or np.min(x[i:finish])<-.46:
            b=first((ahead(z,6)>.022),begin,i+2,2)
            return i if b is None else b
    return None

def bowls(e):
    for j in range(e.p.shape[1]):
        other=[k for k in range(e.p.shape[1]) if k!=j]
        near=norm(e.p[:,j,None,:2]-e.p[:,other,:2])
        horiz=near.min(axis=1)
        z=e.z[:,j]; u=e.up[:,j]
        tilted=(u<.67)&(z<z[0]+.06)
        for i,end in runs(tilted,16):
            if i<30:continue
            a=start_motion((delta(u,3)<-.064)|(delta(z,3)<-.014),i,10)
            e.add(a,bowl_recovery(e,j,i+13),f'bowl_{j+1}','碗在接触后明显侧翻并持续偏离正常放置姿态')
        for i,end in runs(z>z[0]+.046,8):
            if end<140 or end>=e.n-13:continue
            close_before=float(np.min(horiz[max(i,end-15):end+2]))
            dist_after=float(np.median(horiz[end+3:end+13]))
            if not .048<dist_after<.155 or close_before>=.107:continue
            if np.median(z[end+3:end+13])>z[0]+.027:continue
            # Moving a bowl that remains joined to another bowl is a normal transfer.
            paired=(near[end+5]<.039)&(np.abs(z[end+5]-e.z[end+5,other])>.012)
            if np.any(paired):continue
            a=first(delta(z,3)<-.014,max(i,end-11),end+1,2)
            if a is not None:
                e.add(a,bowl_recovery(e,j,end+15),f'bowl_{j+1}','搬运中的碗落在目标碗旁，近邻碗未形成嵌套','medium')

def bowl_recovery(e,j,start):
    z=e.z[:,j]; p=e.p
    for i,end in runs((z>z[0]+.047)&(e.t>=start),9):
        near=norm(p[:,j,None,:2]-p[:,:,[0,1]])
        nearest=np.min(np.delete(near,j,axis=1),axis=1)
        early=np.min(nearest[max(i-6,0):i+1])
        later=np.min(nearest[i:min(end+8,e.n)])
        if later <.058 and early-later>.026 and np.max(e.up[i:end,j])>.73:
            onset=first(ahead(z,5)>.014,max(start,i-8),i+1,2)
            return i if onset is None else onset
    return None

def tower(e):
    if e.p.shape[1]!=8:return
    p=e.p
    for j,lower,upper in [(0,.799,.866),(7,.844,.928),(3,.877,.956),(4,.902,.996)]:
        z=e.z[:,j]; u=e.y_up[:,j] if j==4 else e.up[:,j]
        dxy=norm(p[:,j,:2]-[0,-.10])
        stationary=uniform_filter1d(e.speed[:,j],size=5)<.002
        stable=(z>lower)&(z<upper)&(u>.91)&(dxy<.075)&stationary
        for i,end in runs(stable,15):
            if end>=e.n-14:continue
            follow=slice(end,min(e.n,end+36))
            change=(z<z[i:end].mean()-.021)|(u<.80)|(dxy>.096)
            if not any(v-s>=8 for s,v in runs(change[follow])):continue
            a=start_motion((e.speed[:,j]>.004)|(delta(u,3)<-.03),end,9)
            b=None
            for k,l in runs(stable,16):
                if k<=end+22:continue
                b=first((ahead(z,7)>.018)|(ahead(dxy,9)<-.025),max(end+14,k-65),k+1,3)
                if b is None:b=k
                break
            e.add(a,b,f'block_{j}',f'已搭好的{"层板" if j in (0,7) else "顶块"}离开稳定支撑位置')
    # A second board can slip during the initial hand-to-board transfer, before
    # its height exceeds the normal transport threshold.
    j=7
    q=e.up[:,j]
    z=e.z[:,j]
    d=norm(p[:,j,:2]-p[0,j,:2])
    abut=(z<.81)&(d>.04)&(np.abs(q)<.80)&(e.t>445)
    for i,end in runs(abut,12):
        if np.max(z[max(0,i-23):i])<.797 or i>=e.n-12:continue
        a=start_motion((delta(q,4)<-.10)|(delta(z,3)<-.015),i,9)
        b=None
        for k,l in runs((z>.848)&(e.t>i+18),14):
            if np.min(norm(p[k:l,j,:2]-[0,-.10]))<.075:
                b=first(ahead(z,7)>.019,max(i+14,k-24),k+1,2) or k
                break
        e.add(a,b,'block_7','第二层板在搬到支撑前发生侧翻，随后落回桌面','medium')
    for j,base in [(3,.877),(4,.902),(7,.850)]:
        start={'3':535,'4':600,'7':440}[str(j)]
        z=e.z[:,j]; dxy=norm(p[:,j,:2]-[0,-.10])
        for i,end in runs((z>z[0]+.048)&(e.t>=start),8):
            if end>=e.n-15:continue
            settled=slice(end+4,min(e.n,end+17))
            fell=float(np.median(z[settled]))<min(base-.025,z[0]+.022)
            if not fell or np.min(dxy[max(i,end-22):end+2])>.21:continue
            a=first(delta(z,3)<-.022,max(i,end-14),end+2,2)
            if a is None:continue
            b=None
            for k,l in runs((z>z[0]+.05)&(e.t>=end+17),10):
                if np.min(dxy[k:l])<.09 and np.max(z[k:l])>base:
                    b=first(ahead(z,7)>.021,max(end+17,k-11),k+1,2) or k
                    break
            e.add(a,b,f'block_{j}',f'{"上层板" if j==7 else "顶块"}抬起后掉回低处，未在该次放置落在塔上')

def mahjong(e):
    if e.p.shape[1]<22:return
    face=[p.rsplit('_',1)[0] for p in json.loads(str(e.state['rigid_inst_names']))]
    # The opponent's four tiles are spatially distinct from the robot hand.
    forward=np.where(e.y[0]>.027)[0]
    discarded=[j for j in forward if e.up[0,j]<.40 and np.max(e.up[12:min(98,e.n),j])>.78]
    wanted=face[discarded[0]] if len(discarded)==1 else None
    upright=np.abs(1-2*(e.q[:,:,2]**2+e.q[:,:,3]**2)) # local X is vertical for an upright hand tile
    if wanted:
        for j in range(12):
            if face[j]==wanted or upright[0,j]<.92:continue
            for i,end in runs((upright[:,j]<.72)&(e.up[:,j]>.55)&(e.t>58),17):
                a=start_motion((delta(upright[:,j],4)<-.085)|(delta(e.up[:,j],4)>.14),i,10)
                b=first((upright[:,j]>.90)&(e.t>end-4),max(end-5,i+14),stable=10)
                e.add(a,b,f'hand_tile_{j}','被碰动的非同牌面手牌翻倒，持续退出原立牌状态')
        matching=[j for j in range(12) if face[j]==wanted]
        for j in matching:
            face_up=e.up[:,j]
            for i,end in runs((face_up<.74)&(e.t>63),19):
                if i<79 or np.max(face_up[max(70,i-27):i])<.84:continue
                a=start_motion(delta(face_up,4)<-.09,i,7)
                b=first((face_up>.90)&(e.t>=end-3),max(end-3,i+10),stable=15)
                e.add(a,b,f'hand_tile_{j}','已经翻开的同牌面手牌回弹，重新偏离翻开状态')
        if matching and not e.success:
            orientations=e.up[:,matching]
            group=np.sum(orientations>.85,axis=1)
            incomplete=(group>0)&(group<len(matching))&(e.t>72)
            if group[-1]<len(matching):
                for i,end in runs(incomplete,40):
                    if i>=285: break
                    rear=group[min(i+34,e.n-1)]
                    if rear==group[-1]:
                        a=i+16
                        b=first((group==len(matching))&(e.t>=a+10),a+10,stable=12)
                        e.add(a,b,'matching_group','翻牌动作后同牌面组仍有牌未翻开','medium')
                        break
    j=21; q=e.q[:,j]; z=e.z[:,j]; p=e.p[:,j]; speed=e.speed[:,j]
    distance=norm(p[:,:2]-[.319,-.15])
    # Accepted alternatives include holding the tile in the required pose at the cutoff.
    angular=1-np.abs(np.sum(q*np.r_[q[:1],q[:-1]],axis=1))
    for i,end in runs((z>.848)&(e.t>205),9):
        if end>=e.n-12:continue
        region=slice(end+4,end+17)
        q_placement=np.abs(np.sum(q*np.array([.7071,.7071,0,0]),axis=1))
        off_angle=float(np.median(q_placement[region]))<.984
        off_pos=float(np.median(distance[region]))>.030
        if not (off_angle or off_pos):continue
        a=first((delta(z,3)<-.022)|(angular>.008),max(i,end-15),end+1,2)
        if a is None:continue
        b=first((z>.864)&(distance<.085)&(ahead(distance,8)<-.015),end+13,stable=4)
        e.add(a,b,'replacement','补牌离开夹持高度后仍侧倒或落在牌列目标区外',
              'high' if np.median(q_placement[region])<.94 or np.median(distance[region])>.051 else 'medium')
    if not e.success and not any(label['object']=='replacement' for label in e.labels) and len(e.t)>410:
        base_change=norm(p-p[0])
        if np.max(z)<.855 and np.max(base_change[185:370])>.014 and base_change[-1]<.16:
            a=first((speed>.0022)&(base_change>.009),200,360,2)
            if a is not None:e.add(a,None,'replacement','备用牌受到碰动但未被持续抬起搬往牌列','medium')
        if np.max(z)> .87 and z[-1]>.840 and distance[-1]>.018:
            q_close=np.abs(np.sum(q*np.array([0,.7071,.7071,0]),axis=1))
            stuck=(z>.84)&(distance>.017)&(q_close<.96)&(uniform_filter1d(speed,11)<.0022)
            a=first(stuck,295,stable=28)
            if a is not None:e.add(a,None,'replacement','补牌接近末端后长期滞留在牌列外侧','medium')

def cloth(e):
    name=json.loads(str(e.state['garment_names']))[0]
    asset=int(name.rsplit('/',1)[1].split('_')[-2])
    ids=read(ASSETS/f'{asset:05}'/'metadata.json')['passive']['functional']
    samples=e.state['garment_0_points']
    keys={name:samples[:,meta['id']].mean(axis=1) for name,meta in ids.items() if meta.get('id')}
    orientation=e.state['garment_root'][0,0,3:]
    axes=Rotation.from_quat(orientation,scalar_first=True).as_matrix()
    def relative(key,ref):
        return uniform_filter1d((keys[key]-keys[ref])@axes,size=5,axis=0)
    grip=np.mean(e.state['robot_grip_pos'][:,:2,:],axis=2)
    for j,side,opp,phase,checkpoint in [(0,'left','right',58,109),(1,'right','left',151,208)]:
        if checkpoint+11>=e.n:continue
        rel=relative(f'{side}_sleeve',f'{opp}_chest')
        error=norm(rel[:,:2])
        z=keys[f'{side}_sleeve'][:,2]
        high=max(.167,min(.195,error[0]*.56))
        if np.median(error[checkpoint-4:checkpoint+11])<high:continue
        if np.min(error[phase:checkpoint+11])<high-.035:
            a=first(delta(error,5)>.037,phase,checkpoint+2,2)
        else:
            # The stock policy closes a finger at the sleeve then travels toward the chest.
            # Look for carry-off while the sleeve tip stays in its original region.
            hold=runs((grip[:,j]<.016)&(e.t>=phase-22)&(e.t<checkpoint),4)
            move=norm(ahead(e.state['robot_arm_pos'][:,j],5))
            a=next((k for k,_ in runs((move>.08)&(e.t>=phase)&(error>high),3) if k<min(phase+22,checkpoint)),None) if hold else None
        if a is None:continue
        b=None
        for k,end in runs((error<high-.035)&(e.t>=checkpoint+20),17):
            b=first(ahead(error,7)<-.035,max(checkpoint,k-27),k+1,3)
            if b is None:b=k
            break
        e.add(a,b,f'{side}_sleeve',f'{"左" if j==0 else "右"}袖端在尝试收袖后仍明显偏在衣身外侧','medium')
    if e.n<280:return
    hem=[]
    for side in ['left','right']:
        rel=relative(f'{side}_hem',f'{side}_shoulder')
        hem.append(-rel[:,1])
    extent=np.maximum(hem[0],hem[1])
    if np.median(extent[274:min(293,e.n)])>.141 and np.max(extent[:25])>.18:
        motion=norm(ahead(e.state['robot_arm_pos'][:,:2,:],6)).max(axis=1)
        outside=extent>.146
        a=first((delta(extent,5)>.019)&outside,239,272,2)
        if a is None:
            a=first((motion>.065)&outside,246,267,3)
        if a is None:
            # At the apex of the two-hand lift, a hem still outside the fold is visibly lagging.
            angles=e.state['robot_arm_pos'][:,:2]
            moving=norm(ahead(angles,4)).mean(axis=1)
            local=range(244,min(260,e.n))
            a=max(local,key=lambda i:moving[i])
            if moving[a]<.025 and not np.any(grip[230:250]<.017):return
        b=None
        for k,end in runs((extent<.118)&(e.t>293),14):
            b=first(ahead(extent,8)<-.03,max(294,k-35),k+1,2)
            if b is None:b=k
            break
        e.add(a,b,'body_hem','下摆翻起后未持续向衣身合拢，退手后仍外露','medium')

def liquid(e):
    if e.p.shape[1]!=2:return
    fluid=e.state['fluid_0_particles']
    step_idx=e.state['fluid_step_idx']
    assert len(fluid)==len(step_idx)
    indices=np.searchsorted(e.steps,step_idx).clip(0,e.n-1)
    xy=fluid[:,:,:2]+e.p[0,0,:2]
    # Particle positions use the fixed initial bottle-centered coordinate system.
    dist=norm(xy-e.p[indices,None,1,:2])
    z=fluid[:,:,2]
    moving=norm(fluid-fluid[0])>.016
    motion=norm(delta(fluid,1))>.0016
    settled_mask=(z>-.095)&(z<-.077)&(dist>.058)&moving
    noutside=settled_mask.sum(axis=1)
    in_flow=((dist<.031)&(z>-.074)&(z<-.023)&moving).sum(axis=1)
    changes=((dist>.05)&(dist<.15)&(z>-.077)&(z<-.042)&moving&motion).sum(axis=1)
    tipping=1-2*(e.q[:,1,1]**2+e.q[:,1,2]**2)
    spill_events=runs(noutside>(160 if e.success else 100),10)
    target_change=None
    for a,_ in spill_events:
        if a<40:continue
        # The spill can first be seen as an off-rim flow, before substantial pooling.
        start=max(42,a-16)
        anchor=first(changes>24,start,a+1,2)
        if anchor is None:anchor=a
        target_change=int(indices[anchor])
        break
    for a,end in runs(tipping<.69,10):
        if a<15:continue
        onset=start_motion(delta(tipping,4)<-.045,a,12)
        if target_change is None or abs(target_change-onset)<25:
            target_change=None
        recovered=first((tipping>.90)&(e.t>end-3),max(a+13,end-3),stable=10)
        b=None
        if recovered is not None:
            local_start=np.searchsorted(indices,recovered)
            for k,l in runs((ahead(in_flow,10)>120)&(np.arange(len(in_flow))>=local_start),6):
                if np.median(in_flow[k+5:min(k+20,len(in_flow))])>350:
                    b=int(indices[k]);break
        e.add(onset,b,'cup_tilt','杯体明显倾倒或持续歪斜，液体接收受阻')
    if np.max(in_flow)<350:
        bottle=e.up[:,0]
        low=(e.z[:,0]<e.z[0,0]+.025)
        for k,l in runs((bottle<.65)&low,15):
            if k<12:continue
            a=start_motion(delta(bottle,4)<-.055,k,8)
            e.add(a,None,'bottle_pick','抓取时瓶身明显倒在桌面，未形成稳定抬瓶')
            break
    if target_change is not None:
        a=target_change
        b=None
        for k,l in runs((ahead(in_flow,10)>150)&(np.arange(len(in_flow))>a+23),6):
            # Require a fresh interval of in-cup flow after exterior deposition stops.
            surface=delta(noutside,9)
            if np.max(surface[k:min(k+17,len(surface))])>55:continue
            if (np.median(in_flow[max(0,k-15):k])<220
                and np.median(in_flow[k+6:min(k+18,len(in_flow))])>380):
                b=int(indices[k])
                break
        e.add(a,b,'pour_stream','杯外出现持续液体落点，回溯到液流首次偏离杯沿',
              'high' if np.max(noutside)>450 else 'medium')

DETECTORS={
 'build_tower':tower,'fold_clothes':cloth,'make_kong':mahjong,
 'pour_liquid_into_cup':liquid,'put_bottles_into_dustbin':bottles,'stack_bowls':bowls,
}

def validate_meta(path):
    meta=read(path)
    rnd,task,selector,layout=path.relative_to(ROOT).parts[1:5]
    r=int(rnd[-1])
    sel=int(selector.removeprefix('selector'))
    lay=int(layout.removeprefix('layout'))
    assert meta['task']==task
    success=meta['success']
    suffix='success' if success else 'fail'
    videos={cam:str((path.parent/f'rollout_cam_{cam}_{suffix}.mp4').relative_to(ROOT)) for cam in VIEWS}
    ident=f'clean{r}_{task}_s{sel}_l{lay}'
    counts=[]
    for path in videos.values():
        with av.open(str(ROOT/path)) as container:
            s=container.streams.video[0]
            assert float(s.average_rate)==25
            counts.append(s.frames)
    assert len(set(counts))==1,(ident,counts)
    return dict(id=ident,task=task,round=r,selector=sel,layout=lay,success=success,
                steps=meta['steps'],frames=counts[0],fps=25,score_curve=meta.get('score_curve') or [],videos=videos)

def video_points(ep, evidence):
    """Read the original head clip and measure visual change at proposed points.

    This rejects frozen/missing evidence as high-confidence. It does not identify the
    object visually, so algorithmic proposals remain a distinct provenance.
    """
    n=ep['frames']
    centers=sorted({p[k] for p in evidence for k in ('a','b') if p[k] is not None})
    if not centers:return []
    frames={max(0,min(n-1,c+d)) for c in centers for d in (-8,-4,0,5,12)}
    buf={}
    with av.open(str(ROOT/ep['videos']['head'])) as container:
        for i,img in enumerate(container.decode(video=0)):
            if i in frames:
                buf[i]=img.reformat(width=160,height=120,format='gray').to_ndarray()[32:98,12:149].astype(np.int16)
                if len(buf)==len(frames):break
    if len(buf)!=len(frames):
        raise ValueError(f'{ep["id"]}: video did not decode candidate windows')
    audit={}
    for c in centers:
        before=buf[max(c-8,0)]
        after=buf[min(c+12,n-1)]
        pct=float((abs(after-before)>13).mean())
        audit[c]=round(pct,4)
    for p in evidence:
        p['head_change_fraction']=audit[p['a']]
        if p['b'] is not None:p['recovery_head_change_fraction']=audit[p['b']]
        if audit[p['a']]<.003:p['confidence']='medium'
    return evidence

def score_hints(ep, historical):
    n=ep['frames']
    result=[]
    curve=[(step,val) for step,val in ep['score_curve'] if val is not None]
    for pair,next_pair in zip(curve,curve[1:]):
        if pair[1] > next_pair[1]:
            f=min(n-1,round((next_pair[0]-1)*(n-1)/max(1,ep['steps']-1)))
            result.append({'frame':f,'reason':f'RoboDojo 采样下降 {pair[1]:g}→{next_pair[1]:g}，回看前一个采样区间'})
    if historical is not None:
        for start,end in runs(np.asarray(historical)<=2,22):
            result.append({'frame':start,'reason':'FLORA 低分段起点，结合原录像判断是否有可见事件'})
    return sorted(result,key=lambda h:h['frame'])[:10]

def run_job(args):
    path,old,historical=args
    ep=validate_meta(path)
    ep['hints']=score_hints(ep,historical)
    if old is not None:
        assert ep['id']==old['id'] and ep['frames']==old['frames'] and ep['success']==old['success']
        ep.update(events=old['events'],notes=old['notes'],status='labeled',method=old['method'],evidence=[])
        return ep
    try:
        with np.load(path.parent/'objstate.npz') as state:
            e=Episode(ep,state)
            assert e.steps[-1]==ep['steps']
            DETECTORS[ep['task']](e)
            events,evidence=e.output()
            video_points(ep,evidence)
    except (ValueError,KeyError,OSError,AssertionError,BadZipFile) as exc:
        ep.update(events=[],evidence=[],notes=f'状态读取或对齐异常。{exc}',status='pending',method='needs_video_review')
        return ep
    notes='；'.join(p['reason'] for p in evidence)
    if not events:
        notes='自动筛查未检出可定点的事件。'
        if not ep['success']:
            notes+='原始终局为失败，仍需查看视频定位。'
    status='pending' if (not ep['success'] and not events) or any(p['confidence']=='medium' for p in evidence) else 'automatic'
    ep.update(events=events,evidence=evidence,notes=notes,status=status,method='state_video_prescreen')
    return ep

def id_for(path):
    rnd,task,sel,layout=path.relative_to(ROOT).parts[1:5]
    return f'clean{rnd[-1]}_{task}_s{sel.removeprefix("selector")}_l{layout.removeprefix("layout")}'

def main():
    old={e['id']:e for e in read(OLD)['episodes']}
    paths=sorted(ROOT.glob('data/farm_clean_r*/*/selector*/layout*/episode.json'))
    records=read(ROOT/'flora_web_v3.json')['episodes']
    historical={r['id']:r['frame_scores'] for r in records if r.get('media_alignment','aligned')=='aligned'}
    args=[(p,old.get(id_for(p)),historical.get(id_for(p))) for p in paths]
    with (TMP/'batch.jsonl').open('w') as out:
        with ProcessPoolExecutor(max_workers=12) as pool:
            for k,ep in enumerate(pool.map(run_job,args,chunksize=3),1):
                out.write(json.dumps(ep,ensure_ascii=False)+'\n')
                if k%60==0:
                    print(f'{k}/{len(args)}',flush=True)
                    out.flush()

if __name__=='__main__':
    main()
