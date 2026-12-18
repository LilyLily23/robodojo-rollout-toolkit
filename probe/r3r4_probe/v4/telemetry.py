"""Extract strictly past robot tracking signals at each query."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np


def rms(v,axis=0):
    return np.sqrt(np.mean(v*v,axis=axis))


def measured(record,step):
    if not step:
        return np.zeros(116,dtype=np.float32)
    start=max(0,step-50)
    arm=np.column_stack([record[f"state_{side}_arm_joint_state"][start:step] for side in ("left","right")])
    command=np.column_stack([record[f"action_{side}_arm_joint_state"][start:step] for side in ("left","right")])
    tip=np.column_stack([record[f"ee_{side}_arm_joint_state"][start:step,:3] for side in ("left","right")])
    grip=np.column_stack([record[f"action_{side}_ee_joint_state"][start:step] for side in ("left","right")])
    gap=(arm-command+np.pi)%(2*np.pi)-np.pi
    arm_diff=np.diff(arm,axis=0,prepend=arm[:1])
    tip_diff=np.diff(tip,axis=0,prepend=tip[:1])
    vals=[arm[-1],tip[-1],grip[-1],arm[-1]-arm[0],tip[-1]-tip[0],grip[-1]-grip[0],
          rms(gap),rms(gap[-10:]),gap[-1],rms(arm_diff),rms(arm_diff[-10:]),
          rms(tip_diff),rms(tip_diff[-10:]),rms(grip),np.ones(2)]
    x=np.concatenate(vals).astype(np.float32)
    if x.shape!=(116,) or not np.isfinite(x).all():
        raise ValueError(f"Inconsistent telemetry at step {step}: {x.shape}")
    return x


def extract(row,root):
    case=root/f"round-{row['round']:02d}"/row["task"]/f"selector{row['selector']}"/f"layout{row['layout']}"/"traj.npz"
    with np.load(case,allow_pickle=False) as packet:
        data=dict(packet)
    if row["steps"]!=len(data["state_left_arm_joint_state"]):
        raise ValueError(f"Trajectory clock mismatch: {case}")
    return np.stack([measured(data,t) for t in row["clocks"]])


def main(cache,root,output):
    data=json.loads((cache/"manifest.json").read_text())["episodes"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        values=list(pool.map(lambda row:extract(row,root),data))
    x=np.concatenate(values)
    np.save(output,x)
    print(f"Validated {len(x)} causal telemetry vectors of dimension {x.shape[1]}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cache","raw","out"):p.add_argument(f"--{k}",type=Path,required=True)
    a=p.parse_args()
    main(a.cache,a.raw,a.out)
