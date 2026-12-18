#!/usr/bin/env python3
"""Evaluate real policy chunk overlap at execution and observation query clocks."""

import argparse
import json
from pathlib import Path

import numpy as np

from arx_kinematics import WristPositions, acc_score
from audit_anchor import actual_state, compare, qclock, stamped
from live_driver import demand
from opportunities import HERE, sha256_file, write_json


def accumulate(q, available_ms, xyz, stream, last, ema, smoothing, clock_name):
    if last is None or q <= last[0]:
        return None, ema
    advance = q - last[0]
    raw = acc_score(last[1], xyz, advance)
    if raw is None:
        return None, None
    ema = raw if ema is None else smoothing*ema+(1-smoothing)*raw
    n = len(xyz)-advance
    delta = np.asarray(xyz)[:n]-last[1][advance:]
    return {"observed_at":q,"available_at_if_paused":q,"projected_available_at_if_25hz":q+available_ms/40.0,
            "previous_q":last[0],"previous_stream":last[2],"stream":stream,"overlap_steps":n,"acc_raw":raw,
            "acc_ema":ema,"suffix_end_effector_mae_mm":float(np.mean(np.abs(delta))*1000),"history":clock_name},ema


def streams(records, chunks, fk, scope):
    selected = [(r,fk(a)) for r,a in zip(records,chunks,strict=True)]
    out=[]
    history=None
    ema_09,ema_05=None,None
    for r,xyz in selected:
        kind=r["query"]["stream"]
        if scope=="drive-only" and (kind not in ("drive","branch","branch-stock-noise") or not r["executed_count"]):
            continue
        if scope=="shadow-to-last-stock" and kind not in ("rebuild","shadow","shadow-stock-noise"):
            continue
        if scope=="shadow-to-last-stock" and kind=="rebuild":
            history=(r["observed_at"],xyz,kind)
            ema_09,ema_05=None,None
            continue
        a,ema_09=accumulate(r["observed_at"],r["client_ready_ms"],xyz,kind,history,ema_09,.9,scope)
        _,ema_05=accumulate(r["observed_at"],r["client_ready_ms"],xyz,kind,history,ema_05,.5,scope)
        if a:
            a.update(acc_ema_05=ema_05,rpc_id=r["rpc_id"])
            out.append(a)
        if scope != "shadow-to-last-stock":
            history=(r["observed_at"],xyz,kind)
    return out


def issued_plan_overlaps(records, chunks, fk, archived, replay_only):
    points=[]
    history=None
    ema_09,ema_05=None,None
    for record, chunk in zip(records,chunks,strict=True):
        kind=record["query"]["stream"]
        if ((replay_only and kind not in ("shadow","shadow-stock-noise")) or
                (not replay_only and (kind not in ("drive","branch","branch-stock-noise") or not record["executed_count"]))):
            continue
        q=record["observed_at"]
        if history is None or replay_only:
            start=q//50*50
            if replay_only and (history is None or history[0]!=start):
                ema_09,ema_05=None,None
            history=(start,fk(archived[start]),"archived-issued-plan")
        xyz=fk(chunk)
        point,ema_09=accumulate(q,record["client_ready_ms"],xyz,kind,history,ema_09,.9,"actual-issued-plan")
        _,ema_05=accumulate(q,record["client_ready_ms"],xyz,kind,history,ema_05,.5,"actual-issued-plan")
        if point:
            points.append(point | {"acc_ema_05":ema_05,"rpc_id":record["rpc_id"]})
        if not replay_only:
            history=(q,xyz,kind)
    return points


def summarize(points, windows):
    peak=max(points,key=lambda r:r["acc_raw"]) if points else None
    tl=windows.get("threat_window")
    before=[r for r in points if tl and tl[0]<=r["observed_at"]<tl[1]]
    early=[r for r in points if tl and tl[0]<=r["observed_at"] and r["projected_available_at_if_25hz"]<tl[1]]
    return {"usable_points":len(points),"peak":peak,"risk_observations":before,"risk_returns_in_window_at_25hz":early,
            "median_ms_in_best_overlap":float(np.median([r["suffix_end_effector_mae_mm"] for r in points])) if points else None}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--cell",type=int,required=True)
    p.add_argument("--branches",type=Path,nargs="+",required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    demand(a.output.resolve().is_relative_to(HERE),"Keep report in race-3")
    cell=json.loads(a.plan.read_text())["cells"][a.cell]
    fk=WristPositions()
    compared={}
    source = Path(cell["source"]).resolve(strict=True)
    source_receipt = source / "acceptance.json"
    accepted = json.loads(source_receipt.read_text())["files"]
    archived_file = source/"record/chunks.npz"
    demand(sha256_file(archived_file)==accepted["record/chunks.npz"]["sha256"],"Original issued chunk evidence changed")
    with np.load(archived_file, allow_pickle=False) as data:
        archived=dict(zip(data["query_step"].tolist(),data["chunks"],strict=True))
    for folder in a.branches:
        file=folder/"live-audit.json"
        seal=json.loads(file.read_text())
        expected=seal["files"]["variable-whitebox.npz"]
        demand(sha256_file(folder/"variable-whitebox.npz")==expected,"Whitebox array changed")
        r=seal["query_summaries"]
        with np.load(folder/"variable-whitebox.npz",allow_pickle=False) as arr:
            chunks=arr["chunk"]
        exact=False
        summaries={}
        if seal["schema"]=="tower-race3-archived-prefix/v1":
            demand(seal["source_acceptance"]["sha256"]==sha256_file(source_receipt),"Branch archived commands have a different source")
            stamped(folder, seal["files"])
            qclock(folder,seal)
            replay_only=seal["mode"]=="archive-replay"
            through=seal["steps"] if replay_only else seal["first_changed_command_step"]-1
            state=compare(actual_state(folder,seal["steps"]),actual_state(source,cell["steps"]),through)
            exact=replay_only and state["strict_state_match"]
            active=issued_plan_overlaps(r,chunks,fk,archived,replay_only)
            summaries["actual-issued-plan"]={"points":active,"summary":summarize(active,cell["reference"] if exact else {}),
                                             "archived_physical_state_prefix":state}
        for mode in ("drive-only","shadow-to-last-stock","all-consecutive-rpcs"):
            points=streams(r,chunks,fk,mode)
            summaries[mode]={"points":points,"summary":summarize(points,cell["reference"] if exact else {})}
        compared[seal["mode"]]={"strict_archive_clock":exact,"audit_sha256":sha256_file(file),"queries":len(r),"stream":summaries}
        print(seal["mode"],[(m,v["summary"]["usable_points"]) for m,v in summaries.items()])
    write_json(a.output,{"schema":"tower-race3-actual-overlap-acc/v1","task_id":cell["id"],"published_definition":"https://arxiv.org/html/2606.21386v2#S3.SS2",
        "transform":"X5 link6 forward kinematics; mean over both arms and 3 dimensions; Cartesian per-dimension range floor 1 mm",
        "stock_overlap":0,"nominal_horizon":50,"ema_primary":.9,"true_reference_only_for_archived_exact_replay":True,
        "joint_config_sha256":sha256_file(fk.joints),"urdf_sha256":sha256_file(fk.urdf),"root_config_sha256":sha256_file(fk.roots),"branches":compared})


if __name__=="__main__":
    main()
