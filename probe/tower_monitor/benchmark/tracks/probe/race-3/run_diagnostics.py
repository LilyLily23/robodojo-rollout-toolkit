#!/usr/bin/env python3
"""Prepare and capture fixed-noise features for train-layout diagnostics."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4

import numpy as np

from offline_shadow import CAMERAS, INSTRUCTION, decode
from opportunities import HERE, REFERENCES, TRAIN, WHITE_LIST, allowlist, open_inputs, read_jsonl, registered_inputs, require, sha256_file, write_json
from captures import ARCHIVE, archive_rows, checked_file
from race3_rpc import HEADER, Episode, make_query, server_info

PREPARED = "diagnostic-prepared.json"
RESULT = "diagnostic-rpc.json"
ARCHIVE_ROLE = ("fit", "calibration")
CAMERA_NAMES = tuple(value[0] for value in CAMERAS.values())


def ordered(key, scope):
    return sha256(f"race3-fixed-prior/17003/{scope}/{key}".encode()).digest()


def archive_cohorts(allowed, reviewed):
    cut = {(r["selector"],r["layout"]) for r in reviewed.values() if r["signals"]["policy_hidden"]}
    pool = {key: row for key, row in archive_rows(ARCHIVE, allowed, reviewed).items()
            if (row["selector"], row["layout"]) not in cut}
    groups = defaultdict(list)
    for key,r in pool.items():
        path = Path(r["episode_dir"]) / "acceptance.json"
        if json.loads(path.read_text())["verdict"] == "pass":
            groups[(r["selector"],r["layout"])].append(key)
    picked = sorted(groups,key=lambda k:ordered(k,"layouts"))
    require(len(picked) >= 36, "Insufficient independent ID layouts for likelihood and calibration")
    chosen = {k:min(groups[k],key=lambda key:ordered(key,"seeds")) for k in picked[:36]}
    return {role:{chosen[k]:pool[chosen[k]] for k in ks} for role,ks in zip(ARCHIVE_ROLE,(picked[:24],picked[24:36]),strict=True)}


def frame_clock(ep):
    repeats = set(ep.query.tolist()[1:])
    mapping, n = {0:0}, 1
    for step in range(1,ep.steps+1):
        mapping[step] = n
        n += 1
        if step in repeats:
            mapping[step] = n
            n += 1
    return mapping,n


def pack_ep(folder, ep, role, qsteps, draws):
    folder.mkdir()
    expected,n_frames = frame_clock(ep)
    files = ep.capture.receipt["files"]
    names = {name:next(path for path in files if path.startswith(f"rollout_{name}_")) for name in CAMERA_NAMES}
    wanted = {expected[q] for q in qsteps}
    images = {encoded:decode(checked_file(ep.capture.folder,ep.capture.receipt,names[name]),wanted,n_frames)
              for name,encoded in CAMERAS.values()}
    traj = checked_file(ep.capture.folder,ep.capture.receipt,"traj.npz")
    rows = []
    with np.load(traj,allow_pickle=False) as state:
        for q in qsteps:
            parts = []
            for side in ("left","right"):
                parts.extend((state[f"state_{side}_arm_joint_state"][q-1],np.clip(state[f"action_{side}_ee_joint_state"][q-1],0,1)))
            src = folder / f"obs-{q:04d}.npz"
            images_row = {name:frames[expected[q]] for name,frames in images.items()}
            with src.open("xb") as out:
                np.savez_compressed(out,state=np.concatenate(parts).astype(np.float32),instruction=np.array(INSTRUCTION),**images_row)
            rows.append({"q":q,"frame":expected[q],"state_after_action":q,"file":src.name,"sha256":sha256_file(src),"draws":draws.get(q,0)})
    return {"id":ep.id,"role":role,"policy_seed":ep.capture.audit["policy_seed"],"round":ep.round,
            "selector":ep.selector,"layout":ep.layout,"steps":ep.steps,"source_episode":str(ep.capture.folder),
            "acceptance_sha256":sha256_file(ep.capture.folder/"acceptance.json"),"captured_q50_queries":ep.query.tolist(),"queries":rows}


def plan(args):
    require(HERE in args.root.resolve().parents,"Diagnostics must stay in the probe track")
    allowed=allowlist(WHITE_LIST)
    reviewed=registered_inputs(TRAIN,allowed)
    refs=read_jsonl(REFERENCES)
    require(reviewed.keys()==refs.keys() and all(r["split"]=="train" for r in refs.values()),"Unexpected reviewed calibration dataset")
    test={key:row for key,row in reviewed.items() if row["signals"]["policy_hidden"]}
    cohort=archive_cohorts(allowed,reviewed) if args.suite in ("q50","phase","mechanisms-calibration","reduced-ace-calibration") else {}
    if args.suite=="mechanisms-calibration":
        manifests=[("calibration",cohort["calibration"])]
    elif args.suite=="reduced-ace-calibration":
        extra=sorted(cohort["fit"],key=lambda key:ordered(key,"independent-ace-cutoff"))[:12]
        manifests=[("calibration",{key:cohort["fit"][key] for key in extra})]
    else:
        manifests=list(cohort.items())+[("test",test)]
    args.root.mkdir()
    items=[]
    paired_steps = {"T-63AB3B38": [550, 570, 574, 575, 577, 578, 579, 580, 581, 585, 595, 600],
                    "T-13097705": [200, 215, 225, 235, 237, 238, 239, 241, 245, 249, 250, 253, 265]}
    for role, manifest in manifests:
        if args.suite=="canary":
            manifest={k:manifest[k] for k in ("T-13097705","T-537EBB74")}
        if args.suite=="mechanisms":
            manifest={k:manifest[k] for k in paired_steps}
        ep_list=open_inputs(manifest,TRAIN.parent if role=="test" else ARCHIVE.parent)
        for ep in ep_list:
            q50=ep.query.tolist()
            draws={}
            if args.suite=="canary":
                steps=[450,485,488,490,491,495,499,500,510]
                draws={485:3,491:3}
            elif args.suite=="mechanisms":
                steps=paired_steps[ep.id]
                draws={q:8 for q in steps}
            elif args.suite=="mechanisms-calibration":
                steps=sorted(q for ts in paired_steps.values() for q in ts)
                draws={q:8 for q in steps}
            elif args.suite in ("phase","reduced-ace-calibration"):
                action_clock=(450,475,485,490,491,495,500,525,575,580,590)
                if args.suite=="reduced-ace-calibration":
                    require(ep.steps>action_clock[-1],"The independent success needs the full detector clock")
                    steps=action_clock
                    draws=dict.fromkeys(steps,2)
                else:
                    steps=[450,465,475,485,488,490,491,495,499,500,510,525,550,575,580,590,600]
                    if role in ("test","calibration"):
                        draws={q:12 for q in action_clock if q<ep.steps}
            else:
                # Compare q50 features only where stock actually queried. No q0 reconstruction.
                steps=q50[1:] if role=="test" else q50[1::2]
            qsteps=[q for q in steps if 0<q<ep.steps]
            if not qsteps:
                continue
            items.append(pack_ep(args.root/ep.id,ep,role,qsteps,draws))
        print(role,len(ep_list),"prepared",flush=True)
    write_json(args.root/PREPARED,{"schema":"tower-race3-fixed-prior-observations/v1","suite":args.suite,"items":items,
              "scope":"accepted three-view H.264 plus previous clipped grip command and measured arm joints",
              "source_hashes":{str(p):sha256_file(p) for p in (TRAIN,REFERENCES,ARCHIVE,WHITE_LIST,Path(__file__))}})
    print(len(items),"episodes",sum(len(x['queries']) for x in items),"queries",sum(q['draws'] for x in items for q in x['queries']),"action draws",flush=True)


def compare_wire(client, obs, header, draws):
    from diagnostic_policy import DRAWS, METHOD, SCHEMA, diagnostic_digest

    utc = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    now=perf_counter_ns()
    received=client._run(client._client.call(METHOD,obs|{HEADER:header,DRAWS:draws},trial_id=client.trial_id,
                         action_case_id=client.action_case_id,repeat_index=client.repeat_index,step=header["query_step"]))
    end=perf_counter_ns()
    result=received.payload.get("result")
    require(received.payload.get("ok") is True and result and result["query"]==header and result["schema"]==SCHEMA
            and result["execution"] is False and received.step==header["query_step"] and received.trial_id==client.trial_id
            and received.evaluation_id==client._client.config.evaluation_id and received.request_id,"Invalid diagnostic RPC receipt")
    tokens,obs_repr,draws_=map(np.asarray,(result["tokens"],result["observation_features"],result["samples"]))
    values=(tokens,obs_repr,draws_)
    require(tokens.shape==(50,1024) and obs_repr.ndim==1 and draws_.shape==(draws,50,14) and
            all(value.dtype==np.float32 and np.isfinite(value).all() for value in values)
            and len(set(result["action_draw_noise_sha256"]))==draws
            and result["rpc_payload_sha256"]==diagnostic_digest(header,*values),"RPC tensors failed validation")
    audit={k:v for k,v in result.items() if k not in ("tokens","observation_features","samples")}
    audit.update(send_monotonic_ns=now,receive_monotonic_ns=end,ready_monotonic_ns=perf_counter_ns(),observed_at=header["query_step"],
                 rpc_id=received.request_id,client_wall_ms=(end-now)/1e6,started_utc=utc)
    return values,audit


def obs_pack(path, raw_sim=False):
    with np.load(path,allow_pickle=False) as x:
        images={encoded:x[f"image_{original}" if raw_sim else encoded] for original,encoded in CAMERAS.values()}
        if raw_sim:
            parts=[]
            for side in ("left","right"):
                parts.extend((x[f"{side}_arm_joint_state"],x[f"{side}_ee_joint_state"]))
            state=np.concatenate(parts).astype(np.float32)
        else:
            state=x["state"]
        return {"images":images,"state":state,"instruction":str(x["instruction"].item())}


def run_item(port, row, target, strict_origin=None):
    from client_server.ws.model_client import WsModelClient

    ledger=target/RESULT
    if ledger.is_file():
        return
    uid=uuid4().hex
    identity=Episode(f"r{row['round']:02d}",row["selector"],row["layout"],row["policy_seed"])
    records=[]
    tokens,representations,samples=[],[],{}
    with WsModelClient(url=f"ws://127.0.0.1:{port}",evaluation_id=f"race3-diagnostic-{uid}",trial_id=row["id"],
                      request_timeout_s=240,max_connect_attempts=1) as client:
        info=server_info(client)
        for index,o in enumerate(row["queries"]):
            path=target/o["file"]
            require(path.resolve().is_relative_to(target.resolve()) and sha256_file(path)==o["sha256"],"Diagnostic observation file changed")
            q, draws=o["q"],o["draws"]
            header=make_query(identity,uid,index,q,"shadow")
            packed=obs_pack(path,o.get("raw_sim",False))
            values,record=compare_wire(client,packed,header,draws)
            require(record["noise_sha256"]==info["fixed_noise_sha256"],"Prior noise changed between observations")
            token,observation,chunk_samples=values
            tokens.append(token); representations.append(observation)
            if strict_origin is not None:
                require(strict_origin[q]==record["observation_sha256"],"Diagnostic inputs differ from the live raw RPC")
            if draws:
                samples[f"q{q:04d}"]=chunk_samples
            record["source_observation_sha256"]=o["sha256"]
            records.append(record)
    data=target/"diagnostic-arrays.npz"
    with data.open("xb") as out:
        np.savez_compressed(out,query_step=np.array([o['q'] for o in row['queries']]),tokens=np.stack(tokens),
                            observation=np.stack(representations),**samples)
    write_json(ledger,{"schema":"tower-race3-diagnostic-evidence/v1","item":row,"replies":records,"policy":info,
                     "arrays_sha256":sha256_file(data)})
    print(row["id"],row['role'],len(records),len(samples),"RPC ms total",round(sum(r['client_wall_ms'] for r in records),1),flush=True)


def prepare_live(args):
    from audit_anchor import actual_state, compare, qclock, stamped

    require(HERE in args.root.resolve().parents, "Diagnostics must stay in the probe track")
    allowed=allowlist(WHITE_LIST)
    row=registered_inputs(TRAIN,allowed)[args.id]
    ep,=open_inputs({args.id:row},TRAIN.parent)
    audit_file=args.live/"live-audit.json"
    receipt=json.loads(audit_file.read_text())
    require(receipt["mode"]=="archive-replay" and receipt["steps"]==ep.steps and
            receipt["source_acceptance"]["sha256"]==sha256_file(ep.capture.folder/"acceptance.json"), "Live raw inputs need the accepted archived prefix")
    stamped(args.live,receipt["files"])
    require(compare(actual_state(args.live,ep.steps),actual_state(ep.capture.folder,ep.steps),ep.steps)["strict_state_match"],
            "Live raw run did not match the full archived state")
    queries,*_=qclock(args.live,receipt)
    args.root.mkdir()
    item=args.root / ep.id
    item.mkdir()
    robust=[]
    for q in queries:
        step=q["observed_at"]
        src=args.live/"raw-queries"/f"obs-{step:04d}.npz"
        dst=item/src.name
        dst.hardlink_to(src)
        robust.append({"q":step,"raw_sim":True,"file":src.name,"sha256":sha256_file(dst),"draws":args.draws,
                       "original_live_observation":q["encoded_observation_sha256"]})
    planned={"id":ep.id,"role":"test","policy_seed":ep.capture.audit["policy_seed"],"round":ep.round,"selector":ep.selector,
             "layout":ep.layout,"steps":ep.steps,"source_episode":str(ep.capture.folder),"acceptance_sha256":sha256_file(ep.capture.folder/"acceptance.json"),
             "captured_q50_queries":ep.query.tolist(),"queries":robust}
    write_json(args.root/PREPARED,{"schema":"tower-race3-fixed-prior-observations/v1","suite":"lossless-live-camera","items":[planned],
               "source_hashes":{str(p):sha256_file(p) for p in (audit_file,TRAIN,REFERENCES,WHITE_LIST)}})
    print(f"{ep.id}: {len(robust)} bit-checked raw live observations, {args.draws} true action samples per observation",flush=True)


def expand_calibration(args):
    require(HERE in args.root.resolve().parents and args.source.resolve().is_relative_to(HERE),
            "Diagnostics must stay in the probe track")
    source=args.source/PREPARED
    parent=json.loads(source.read_text())
    require(parent["suite"]=="q50", "Expand calibration on the original q50 cadence")
    allowed=allowlist(WHITE_LIST)
    reviewed=registered_inputs(TRAIN,allowed)
    cohort=archive_cohorts(allowed,reviewed)["calibration"]
    calibration={ep.id:ep for ep in open_inputs(cohort,ARCHIVE.parent)}
    args.root.mkdir()
    dense=[]
    for row in parent["items"]:
        identifier=row["id"]
        src=args.source/identifier
        dst=args.root/identifier
        if row["role"]=="calibration":
            ep=calibration[identifier]
            dense.append(pack_ep(dst,ep,"calibration",ep.query[1:].tolist(),{}))
            continue
        require((row["selector"],row["layout"]) in allowed,"Prepared observation outside train layouts")
        evidence=json.loads((src/RESULT).read_text())
        require(evidence["item"]==row and evidence["arrays_sha256"]==sha256_file(src/"diagnostic-arrays.npz"),
                "Original held cohort query evidence changed")
        dst.mkdir()
        for item in row["queries"]:
            require(item["sha256"]==sha256_file(src/item["file"]),"Prepared observation changed")
        for name in [item["file"] for item in row["queries"]]+[RESULT,"diagnostic-arrays.npz"]:
            (dst/name).hardlink_to(src/name)
        dense.append(row)
    write_json(args.root/PREPARED, parent | {"suite":"full-q50-calibration","items":dense,
               "source_hashes":parent["source_hashes"] | {str(source):sha256_file(source),str(Path(__file__)):sha256_file(Path(__file__))}})
    print("Same actual q50 fit/test receipts; replaced only calibration with full recorded query grids",
          len(dense),"episodes",flush=True)


def run(args):
    source=args.root/PREPARED
    ledger=json.loads(source.read_text())
    require(ledger["schema"]=="tower-race3-fixed-prior-observations/v1","Unknown diagnostic preparation")
    allowed=allowlist(WHITE_LIST)
    tags={"fit":0,"calibration":1,"test":2}
    for item in sorted(ledger["items"],key=lambda row:tags[row["role"]]):
        require((item["selector"],item["layout"]) in allowed,"Diagnostic went outside iteration train layouts")
        origins = {o["q"]:o["original_live_observation"] for o in item["queries"]} if ledger["suite"]=="lossless-live-camera" else None
        run_item(args.port,item,args.root/item["id"],strict_origin=origins)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    prep=sub.add_parser("prepare")
    prep.add_argument("--root",type=Path,required=True)
    prep.add_argument("--suite",choices=("q50","phase","canary","mechanisms","mechanisms-calibration","reduced-ace-calibration"),required=True)
    prep.set_defaults(fn=plan)
    raw=sub.add_parser("prepare-live")
    raw.add_argument("--root",type=Path,required=True)
    raw.add_argument("--live",type=Path,required=True)
    raw.add_argument("--id",required=True)
    raw.add_argument("--draws",type=int,choices=(0,3,8,12,24,32),default=12)
    raw.set_defaults(fn=prepare_live)
    dense=sub.add_parser("expand-calibration")
    dense.add_argument("--source",type=Path,required=True)
    dense.add_argument("--root",type=Path,required=True)
    dense.set_defaults(fn=expand_calibration)
    go=sub.add_parser("infer")
    go.add_argument("--root",type=Path,required=True)
    go.add_argument("--port",type=int,required=True)
    go.set_defaults(fn=run)
    a=p.parse_args(); a.fn(a)


if __name__=="__main__":
    main()
