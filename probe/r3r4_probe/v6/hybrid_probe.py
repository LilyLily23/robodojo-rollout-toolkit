"""Calibrate a shared alarm budget for immediate and within-chunk forecasts."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from train_probe import Trial, Windows, attach_chunks, attach_flows, attach_history, attach_seams, open_base, stable_prob, write_json
from probe_select import calibration_cutoff, counts, members, old_interval, project, read_segment, shifted, summary
from select_probe import apply_affine, combine_specialists, core_score, forecast_value, interval_value, previous, supported_value
from stream_probe import Detector, FrozenProbe, batched
from slot_probe import OFFSETS, SlotEngine, SlotReadout, expand_rows, fallback_at_slots, infer, pick_scores, route
from onset_select import bootstrap


FORMS = ((1.,0.,0.), (.65,.35,0.), (.35,.65,0.), (.60,.28,.12))


def fit_scale(extended, immediate, slot, keep, forced):
    clean = keep & ~forced & extended.clean.any(1)
    a = extended.negative_max(immediate)[clean]
    b = extended.negative_max(slot)[clean]
    if len(a) < 20:
        raise ValueError("Too few eligible episodes for hybrid weighting")
    q1, q2 = np.quantile(a, [.70,.91,.985]), np.quantile(b, [.70,.91,.985])
    scale = float(np.clip((q1[-1] - q1[0]) / max(.025, q2[-1] - q2[0]), .48, 2.1))
    return scale, float(q1[1] - scale * q2[1])


def grid(onset, slot, params):
    # The complete planned chunk is available, including slots an episode may
    # later terminate before. Choose pulses without looking at that event.
    source = slot.reshape(*onset.shape, len(OFFSETS)).copy()
    source *= np.float32(params["scale"])
    source += np.float32(params["bias"] - params["slack"])
    source[..., 0] = -1.
    if params["routing"] != "all":
        source = route(source.reshape(*source.shape[:-2], -1), params["routing"]).reshape(source.shape)
    source[..., 0] = onset
    return source.reshape(*onset.shape[:-1], -1)


def objective(x):
    r = x["rates"]
    return .42*r["near"] + .51*r["early"] + .07*r["near_success"] - .035*r["weak_empty"] - 3*max(r["off"]-.08,0) - .9*max(.9-r["active"],0)


def read_panels(args, stage, data, query, assignments, archive):
    keys = [*query["recipe"], *[[*s["member"], 1.] for s in query["specialists"].values()]]
    if query.get("interval_support"):
        keys.append([*query["interval_support"]["member"], 1.])
    ids = {r["id"]: r for r in data.rows[:data.n_recent]}
    _, old, raw = read_segment(stage, {tag: assignments[tag] for tag,_,_ in keys})
    bank = project(old, raw, keys)
    selected = [ids[row["id"]] for row in old.rows]
    w = Windows(expand_rows(selected), old.width*len(OFFSETS))
    pool = query.get("pooling", "mean")
    coarse = core_score(bank, query["recipe"], pool)
    values = combine_specialists(old, bank, query["recipe"], query["specialists"], pool)
    forecast = forecast_value(values, previous(values), query["rise"])
    forecast = shifted(old, apply_affine(old, forecast, query.get("tail_affine", {})), query["offsets"])
    iv_raw, _ = old_interval(args.v3, stage, old)
    iv = interval_value(iv_raw, previous(iv_raw, .70), coarse, query["confirm"], query["sustain"])
    iv = supported_value(iv, query.get("interval_support"), bank)
    base = fallback_at_slots(iv, w, old)
    lookup = {key: i for i,key in enumerate(archive[f"{stage}_ids"].tolist())}
    order = np.asarray([lookup[row["id"]] for row in old.rows])
    slot = stable_prob(archive[stage][order])
    return w, forecast, base, slot


def freeze(args):
    data = open_base(args)
    query = json.loads((args.query / "frozen-probe.json").read_text())
    slotcfg = json.loads((args.slot / "slot-frozen.json").read_text())
    assignments, _ = members(args.runs, args.v4)
    with np.load(args.slot / "development-slot-logits.npz", allow_pickle=False) as f:
        w, q, iv, p = read_panels(args, "oof", data, query, assignments, f)
        cal, cal_q, cal_iv, cal_p = read_panels(args, "cal", data, query, assignments, f)
    idx = np.asarray([r["fold"] for r in w.rows])
    windows = [Windows([r for i,r in enumerate(w.rows) if idx[i] == k], w.width) for k in range(3)]
    q_only = pick_scores(grid(q, np.zeros_like(p[...,0]), {"scale": 1., "bias": -2., "slack": 0., "routing": "all"}), w)
    ranks = []
    for coeff in FORMS:
        p_slot = p @ np.asarray(coeff, dtype=np.float32)
        s_only = pick_scores(p_slot, w)
        for iv_shift in (-.008, .0, .010,.019):
            interval_threshold = query["interval_threshold"] + iv_shift
            active = iv > interval_threshold
            forced = (active & w.clean).any(1)
            scales = [fit_scale(w, q_only, s_only, idx != k, forced) for k in range(3)]
            for mode in ("all", "peak", "two"):
                for slack in (-.04, .0, .035, .070, .105):
                    buffers = []
                    for scale,bias in scales:
                        entry = {"scale":scale,"bias":bias,"slack":slack,"routing":mode}
                        s = pick_scores(grid(q,p_slot,entry),w)
                        buffers.append((s,w.negative_max(s)))
                    for budget in (.07,.075,.08):
                        total = np.zeros(10, dtype=int)
                        for k, (s,neg) in enumerate(buffers):
                            keep = idx != k
                            t = calibration_cutoff(neg[keep],forced[keep],budget)
                            total += counts(windows[k], (s[~keep] > np.float32(t)+1e-6) | active[~keep])
                        report = summary(total)
                        ranks.append({"recipe": coeff,"slack":slack,"routing":mode,"interval_threshold":interval_threshold,
                                      "budget":budget,"development":report,"objective":objective(report)})
    okay = [r for r in ranks if r["development"]["passes"]["active"] and r["development"]["passes"]["off"]]
    best = max(okay or ranks, key=lambda r:r["objective"])
    chosen_slots = p @ np.asarray(best["recipe"],dtype=np.float32)
    forced = ((iv > best["interval_threshold"]) & w.clean).any(1)
    scale,bias = fit_scale(w,q_only,pick_scores(chosen_slots,w),np.ones(len(w.rows),bool),forced)
    chosen = {**best,"scale":scale,"bias":bias,"slot_model_hash":slotcfg["hash"],"schema":"rd-hybrid-slots-v1"}
    cal_probs = cal_p @ np.asarray(chosen["recipe"],dtype=np.float32)
    score = pick_scores(grid(cal_q,cal_probs,chosen),cal)
    active = cal_iv > chosen["interval_threshold"]
    cutoff = calibration_cutoff(cal.negative_max(score),(active & cal.clean).any(1),best["budget"])
    chosen["threshold"] = cutoff
    chosen["calibration"] = summary(counts(cal,(score > np.float32(cutoff)+1e-6)|active))
    args.out.mkdir(parents=True,exist_ok=False)
    shutil.copytree(args.query,args.out/"query")
    shutil.copyfile(args.slot/"slot-readout.pt",args.out/"slot-readout.pt")
    write_json(args.out/"hybrid-frozen.json",chosen)
    print("Hybrid development",chosen,flush=True)


def evaluate(args):
    card = json.loads((args.out/"hybrid-frozen.json").read_text())
    frozen = FrozenProbe(args.out/"query")
    source = args.out/"slot-readout.pt"
    if sha256(source.read_bytes()).hexdigest()!=card["slot_model_hash"]:
        raise ValueError("Hybrid schedule weights changed")
    pack = torch.load(source,map_location="cpu",weights_only=True)
    models = [SlotReadout(Trial(**pack["trial"]),pack["dimension"]) for _ in pack["models"]]
    for m,s in zip(models,pack["models"],strict=True):m.load_state_dict(s)
    data = open_base(args)
    keys = {s["key"] for s in pack["features"]} | set().union(*(v.keys for v in frozen.views.values()))
    attach_chunks(data,args.cache)
    attach_flows(data,keys)
    if keys & {"clock_history","command_history","past_chunk"}:
        attach_history(data,args.cache)
    if "seam" in keys:
        attach_seams(data,args.cache)
    specs = [{k:v.numpy() if torch.is_tensor(v) else v for k,v in s.items()} for s in pack["features"]]
    cols=[]
    for c in specs:
        raw=data.raw(c["key"])[:data.n_queries]
        if c["part"] is not None: raw=raw[:,c["part"]]
        r=((raw.astype(np.float32)-c["center"])/c["scale"]).clip(-7,7)
        if c["basis"] is not None:r=((r@c["basis"])/c["axis"]).clip(-7,7)
        cols.append(r)
    x=torch.from_numpy(data.pad(np.concatenate(cols,axis=-1)))
    ids=data.members["validation"]
    rows=data.subset(ids)
    original=Windows(rows,data.T)
    extended=Windows(expand_rows(rows),data.T*len(OFFSETS))
    old,_=old_interval(args.v3,"val",original)
    q,iv=batched(frozen,data,ids,original,old)
    logits=np.mean([infer(model,x,data,ids) for model in models],axis=0)
    probability=stable_prob(logits)@np.asarray(card["recipe"],np.float32)
    score=pick_scores(grid(q,probability,card),extended)
    active=fallback_at_slots(iv,extended,original)>card["interval_threshold"]
    flags=(score>np.float32(card["threshold"])+1e-6)|active
    report=summary(counts(extended,flags))
    detail=extended.score(flags,detail=True)
    detail.pop("details")
    detail.pop("passes_goal")
    result={"release":report,"by_group":detail,"slots":int(extended.valid.sum()),"queries":int(original.valid.sum()),
            "layout_ci95":bootstrap(extended,flags)}
    if args.raw is not None:
        check, diff, mistakes=0,0.,0
        reader={**card,"routing":"all","threshold":2.,"iv_threshold":2.}
        for i,row in enumerate(rows):
            base=args.raw/f"round-{row['round']:02d}"/row["task"]/f"selector{row['selector']}"/f"layout{row['layout']}"
            query=Detector(frozen,args.v3,row["task"])
            slots=SlotEngine(models,specs,reader,args.v3,row["task"])
            stage=np.asarray(extended.rows[i]["source_queries"])
            ix=np.asarray(extended.rows[i]["slots"])
            for j,step in enumerate(row["clocks"]):
                path=base/"probe"/"hidden"/f"query-{j:06d}"/"arrays.npz"
                a=query.score(path,step)
                pulse,_,_=slots.score(path,step)
                live=grid(np.asarray([a["onset_score"]],dtype=np.float32),pulse,card)
                high=live>np.float32(card["threshold"])+1e-6
                high[0] |= a["interval_score"]>card["interval_threshold"]
                take=stage==j
                diff=max(diff,float(np.abs(live[ix[take]]-score[i,np.flatnonzero(take)]).max(initial=0.)))
                mistakes+=int(np.not_equal(high[ix[take]],flags[i,np.flatnonzero(take)]).sum())
                check+=1
        if mistakes or diff>5e-5:raise ValueError(f"Hybrid replay diverged: {mistakes}, {diff}")
        result["stream"]={"queries":check,"mismatches":mistakes,"max_error":diff}
    write_json(args.out/"hybrid-validation.json",result)
    with gzip.open(args.out/"hybrid-validation-queries.jsonl.gz","wt") as file:
        for i,row in enumerate(extended.rows):
            n=len(row["clocks"])
            tracked={k:row[k] for k in ("id","task","clocks","query_frames","slots","source_queries","events")}
            file.write(json.dumps({**tracked,"score":score[i,:n].tolist(),"alarm":flags[i,:n].tolist()},allow_nan=False)+"\n")
    print("Hybrid validation",result["release"],flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","evaluate"))
    for key in ("cache","layers","assignment","v3","out"):
        parser.add_argument(f"--{key}",type=Path,required=True)
    for key in ("query","slot","v4","raw","tokens"):
        parser.add_argument(f"--{key}",type=Path)
    parser.add_argument("--runs",type=Path,nargs="+")
    args=parser.parse_args()
    torch.set_num_threads(2)
    (freeze if args.action=="freeze" else evaluate)(args)
