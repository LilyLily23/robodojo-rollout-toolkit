#!/usr/bin/env python3
"""Measure the moved board and gripper on the originally reviewed robot clocks."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from audit_anchor import actual_state, compare, qclock, stamped
from accepted_scan import runs, support_scan, tower_state
from live_driver import command_matrix
from opportunities import HERE, REFERENCES, read_jsonl, require, sha256_file, write_json


WINDOWS={
    'T-63AB3B38': {'origin':537,'until':620,'members':{'grasped small piece':3,'upper board':7},
                  'snapshots':(537,538,540,541,545,549,550,551,552,570,574,577,578,579,580,581,585,600,620)},
    'T-13097705': {'origin':235,'until':285,'members':{'board released onto base':0},
                   'snapshots':(235,237,238,239,241,245,249,250,253,255,260,265,275,285)},
}


def load(folder):
    with np.load(folder/'objstate.npz',allow_pickle=False) as data:
        saved={k:data[k] for k in ('rigid_pos','rigid_quat','rigid_linvel','rigid_angvel','robot_grip_pos','step_idx')}
        names=json.loads(data['rigid_inst_names'].item())
        convention=json.loads(data['meta'].item())['quat_convention']
    with np.load(folder/'traj.npz',allow_pickle=False) as data:
        commands=command_matrix(data)
        wrists=np.stack([data[f'ee_{side}_arm_joint_state'][:,:3] for side in ('left','right')],axis=1)
    require(np.array_equal(saved['step_idx'],np.arange(1,len(commands)+1)) and convention=='wxyz','Expected dense original control steps and wxyz rigid rotations')
    return saved,names,commands,wrists


def motion(data,spec,names,steps):
    lo,hi=spec['origin'],min(spec['until'],len(steps))
    window=slice(lo-1,hi)
    points={}
    for label,index in spec['members'].items():
        xyz=data['rigid_pos'][:,index].astype(np.float64)
        dr=(xyz-xyz[lo-1])*1000
        dq=data['rigid_quat'][:,index][:,[1,2,3,0]]
        quat=Rotation.from_quat(dq)
        angle=np.rad2deg((quat[lo-1].inv()*quat).magnitude())
        linear=np.linalg.norm(data['rigid_linvel'][:,index],axis=1)
        angular=np.linalg.norm(data['rigid_angvel'][:,index],axis=1)
        travel=np.linalg.norm(dr,axis=1)
        touched=np.flatnonzero((travel[window]>=3.)|(linear[window]>=.05))
        onset=int(lo+touched[0]) if len(touched) else None
        stable= (linear[window] <= .020) & (angular[window] <= .45)
        rest=next(((lo+a-1,lo+b-1) for a,b in runs(stable) if onset is not None and lo+a-1>onset and b-a+1>=6),None)
        points[label]={'block_index':index,'instance':names[index], 'metric_start':lo,'metric_end':hi,
            'first_excursion_or_speed_step':onset,'first_six_frame_low_speed_run':rest,
            'peak_3d_excursion_mm':float(travel[window].max()),'minimum_vert_delta_mm':float(dr[window,2].min()),
            'max_rotation_from_origin_deg':float(angle[window].max()), 'end_delta_mm':dr[hi-1].tolist(),
            'point_samples':{str(q):{'xyz_delta_mm':dr[q-1].tolist(),'rotation_from_origin_deg':float(angle[q-1]),
                                     'linear_speed_m_s':float(linear[q-1]),'angular_speed_rad_s':float(angular[q-1])}
                             for q in spec['snapshots'] if lo<=q<=hi}}
    return points


def branch(folder,spec,cell,source_state,source_cmd,source_names):
    sealed=folder/'live-audit.json'
    evidence=json.loads(sealed.read_text()) if sealed.is_file() else None
    if evidence is not None:
        source=Path(cell['source'])/'acceptance.json'
        require(evidence['source_acceptance']['sha256']==sha256_file(source),'Run is not anchored to this accepted trajectory')
        stamped(folder,evidence['files'])
        qclock(folder,evidence)
    data,names,commands,wrists=load(folder)
    require(source_names==names,'Rigid instance order changed')
    require(len(commands)>=spec['origin'],'Branch ended before the reviewed window')
    common=min(len(commands),len(source_cmd))
    changes=np.flatnonzero(np.any(commands[:common]!=source_cmd[:common],axis=1))
    first=int(changes[0]+1) if len(changes) else None
    prefix=common if first is None else first-1
    actual=actual_state(folder,len(commands))
    match=compare(actual,source_state,prefix)
    if evidence:
        require(first==evidence['first_changed_command_step'],'Different actual command edge')
    measured=motion(data,spec,names,commands)
    origin=spec['origin']
    cutoff=min(len(commands),spec['until'])
    protected=np.flatnonzero(tower_state(*(value[:origin] for value in source_state[0]))[0][-1]).tolist()
    support=support_scan(actual[0],origin,cutoff,protected) if match['strict_state_match'] and prefix>=origin else None
    result=json.loads((folder/'episode.json').read_text())
    timeline={}
    for q in spec['snapshots']:
        if q>len(commands): continue
        row={'normalized_grip_command':np.clip(commands[q-1,12:],0,1).tolist(), 'measured_grip_joint_position':data['robot_grip_pos'][q-1].tolist(),
             'measured_wrist_xyz_m':wrists[q-1].tolist()}
        if cell['id']=='T-63AB3B38':
            blocks=list(spec['members'].values())
            row['separation_between_small_piece_and_board_centers_mm']=float(np.linalg.norm(data['rigid_pos'][q-1,blocks[0]]-data['rigid_pos'][q-1,blocks[1]])*1000)
        timeline[str(q)]=row
    return {'first_changed_E':first,'identical_command_prefix':prefix,'physical_prefix':match, 'reviewed_member_motion':measured,
            'per_step_operator_state':timeline, 'support_on_original_members':support,'stock_episode_ended':result['episode_end'],
            'stock_real_verdict':result['real_verdict'],'steps':len(commands),
            'wall_policy_ms':sum(r['client_ready_ms'] for r in evidence['query_summaries']) if evidence else None,
            'sources':{k:sha256_file(folder/k) for k in ('objstate.npz','traj.npz','episode.json')}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--cell',type=int,choices=(0,1),required=True)
    p.add_argument('--branches',nargs='*',type=Path,default=())
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    require(a.output.resolve().is_relative_to(HERE),'Output stays within the probe track')
    cell=json.loads(a.plan.read_text())['cells'][a.cell]
    ref=read_jsonl(REFERENCES)[cell['id']]
    source=Path(cell['source'])
    proof=json.loads((source/'acceptance.json').read_text())
    stamped(source,{k:proof['files'][k]['sha256'] for k in ('objstate.npz','traj.npz','episode.json')})
    source_state=actual_state(source,cell['steps'])
    _,names,cmd,_=load(source)
    spec=WINDOWS[cell['id']]
    result={'archive':branch(source,spec,cell,source_state,cmd,names)}
    for folder in a.branches:
        candidate=branch(folder,spec,cell,source_state,cmd,names)
        result[str(folder)]=candidate
    out={'schema':'tower-race3-confirmed-mechanism-motion/v1','id':cell['id'],'annotation':ref['label_risks'][0],
         'window':spec,'measurements':result,'sources':{'study_plan':sha256_file(a.plan),'approved_refs':sha256_file(REFERENCES)},
         'physical_thresholds':{'initial_motion_mm':3.,'initial_speed_m_s':.05,'six_step_stable_linear_m_s':.020,'six_step_stable_angular_rad_s':.45},
         'scope':'Motion and settling on the approved reference member ID. The same step index and distances alone cannot establish physical contact or a causal effect.'}
    write_json(a.output,out)
    for key,entry in result.items():
        print(key,entry['stock_real_verdict']['verdict'],entry['steps'],{k:(round(v['peak_3d_excursion_mm'],2),v['first_six_frame_low_speed_run'])
              for k,v in entry['reviewed_member_motion'].items()},flush=True)


if __name__=='__main__':
    main()
