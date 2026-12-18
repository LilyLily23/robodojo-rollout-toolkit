#!/usr/bin/env python3
"""Describe observed commands and protected structure motion around a strictly paired switch."""

import argparse
import json
from pathlib import Path

import numpy as np

from arx_kinematics import WristPositions
from audit_anchor import actual_state, compare, stamped
from live_driver import command_matrix, demand
from opportunities import HERE, sha256_file, write_json


def relative(reference, point):
    displacement = point-reference
    return {"xyz_mm": (1000*displacement).tolist(),"l2_mm":(1000*np.linalg.norm(displacement,axis=-1)).tolist()}


def branch_metrics(folder, baseline, row, fk):
    with np.load(baseline/"traj.npz", allow_pickle=False) as data:
        original=command_matrix(data)
    with np.load(folder/"traj.npz",allow_pickle=False) as data:
        changed=command_matrix(data)
    receipt=json.loads((folder/"live-audit.json").read_text())
    e=row["first_changed"]["E"]
    end=min(len(original),len(changed),e+15)
    a,b = fk(original[e-2:end]),fk(changed[e-2:end])
    require_one = not np.array_equal(original[e-1],changed[e-1]) and floor_equal(original[:e-1],changed[:e-1])
    demand(require_one, "Direction comparison needs the first different action")
    rigid=actual_state(folder,len(changed))[0]
    prev=float(np.linalg.norm(rigid[2][e-2],axis=-1).max())
    refpos=rigid[0][e-2]
    protected=row["shared_observed_structure"]["candidate"]["protected_blocks"]
    return {"E":e,"end_effector_command_world_frame":{
        "first_candidate_step_from_previous":relative(b[0],b[1]),"first_source_step_from_previous":relative(a[0],a[1]),
        "first_candidate_vs_source":relative(a[1],b[1]),"trajectory_rms_mm":(1000*np.sqrt(np.mean((b-a)**2,axis=(0,2)))).tolist()},
        "first_gripper_candidate_minus_source":(changed[e-1,12:]-original[e-1,12:]).tolist(),
        "committed_blocks":protected,"rigid_max_speed_before_E_mps":prev,
        "protected_state_peak_shift_in_next_16_mm": None if not protected else (1000*np.linalg.norm(rigid[0][e-1:end,protected]-refpos[protected],axis=-1).max(axis=0)).tolist(),
        "specific_first_RPC":row["first_changed"],"audit_sha256":sha256_file(folder/"live-audit.json")}


def floor_equal(a,b):
    return a.shape==b.shape and np.array_equal(a,b)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--branches",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    demand(a.output.resolve().is_relative_to(HERE),"Output must stay with probe evidence")
    audit=json.loads(a.audit.read_text())
    cell=audit["development_cell"]
    src=Path(cell["source"])
    fk=WristPositions()
    result={}
    for mode,value in audit["branches"].items():
        if value["first_changed"] is None or not value["comparison_to_source_prefix"]["strict_state_match"]:
            continue
        folder=a.branches/mode/"build_tower"/f"selector{cell['selector']}"/f"layout{cell['layout']}"
        result[mode]=branch_metrics(folder,src,value,fk)
        print(mode,result[mode]["E"],result[mode]["end_effector_command_world_frame"]["first_candidate_vs_source"])
    write_json(a.output,{"schema":"tower-race3-joint-direction-audit/v1","source_id":cell["id"],"audit_sha256":sha256_file(a.audit),"branches":result})


if __name__=="__main__":
    main()
