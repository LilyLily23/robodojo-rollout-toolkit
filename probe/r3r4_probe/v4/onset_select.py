"""Freeze onset thresholds on out-of-fold and calibration data; evaluate the fixed holdout once."""
import argparse
from collections import defaultdict
from hashlib import sha256
import gzip
import itertools
import json
from math import ceil
from pathlib import Path

import numpy as np

from onset_train import HEADS, stable_prob
from onset_metric import Windows
from prepare import write_json
from rules import decision_signals

BUDGETS=(.075,.09,.105,.12,.135,.145)
FORMULAS={
    "near":(1.,0.,0.,0.,0.),
    "blend":(.64,.36,0.,0.,0.),
    "early":(.34,.66,0.,0.,0.),
    "two_horizons":(.52,.36,0.,.12,0.),
    "after":(.55,.25,.20,0.,0.),
}
TASK_SHRINK=30.


def read(path):
    with gzip.open(path,"rt") as f:
        return [json.loads(line) for line in f]


def paths(run_dirs):
    result={}
    for root in run_dirs:
        names=json.loads((root/"frozen-models.json").read_text())["materialized"]
        for name in names:
            if name in result:
                raise ValueError(f"Duplicate model {name}")
            result[name]=root
    return result


def read_segment(kind,names):
    scores={}
    ref=None
    for name,root in names.items():
        rows=read(root/f"{kind}-{name}.gz")
        if ref is not None and [r["id"] for r in ref]!=[r["id"] for r in rows]:
            raise ValueError(f"Score sets {kind} are misaligned for {name}")
        ref=rows
        scores[name]=[stable_prob(np.asarray(r["logits"],dtype=np.float32)) for r in rows]
    result=Windows(ref)
    return ref,result,scores


def base_state(root,kind,metric):
    card=json.loads((root/"interval-checkpoint.json").read_text())
    if kind=="val":
        bank={r["id"]:r["scores"] for r in read(root/"interval-validation-scores.jsonl.gz")}
        score=metric.pack([bank[row["id"]] for row in metric.rows])
    else:
        score=np.zeros(metric.valid.shape,dtype=np.float32)
        for name,formula,weight in card["recipe"]:
            bank={r["id"]:r["scores"] for r in read(root/f"{kind}-{name}.jsonl.gz")}
            if formula!="stop_after_b":
                raise ValueError("Unexpected v3 combination")
            h=metric.pack([bank[row["id"]]["active"] for row in metric.rows])
            b=metric.pack([bank[row["id"]]["after_b"] for row in metric.rows])
            score+=weight*(stable_prob(h)-.10*stable_prob(b))
    return score>card["threshold"]


def legacy_state(root,kind,metric):
    card=json.loads((root/"release.json").read_text())
    name=card["recipe_key"]
    record={r["id"]:r["scores"] for r in read(root/"extension"/f"{kind}-blend-{name}.jsonl.gz")}
    keys=("strict","flexible")
    scores={}
    for mode in keys:
        rule=card["policies"][mode]
        heads={k:metric.pack([record[r["id"]][k] for r in metric.rows]) for k in ("a25","a50","a11_25","a26_50","active")}
        score,_=decision_signals(heads,rule["params"]["trigger"])
        scores[mode]=(score,rule["cutoff"])
    return scores


def features(metric,raw):
    values={}
    for tag,rows in raw.items():
        for formula,weight in FORMULAS.items():
            values[tag,formula]=metric.pack([r@np.asarray(weight,dtype=np.float32) for r in rows])
    return values


def sum_scores(bank,recipe):
    return sum(weight*bank[name,formula] for name,formula,weight in recipe)


def cutoff_joint(negatives,forced,alpha):
    keep=np.isfinite(negatives)
    n=int(keep.sum())
    if not n:
        raise ValueError("Missing known negative trajectories")
    target=max(0,n-ceil((n+1)*(1-alpha)))
    already=int((forced&keep).sum())
    clear=negatives[keep&~forced]
    if not len(clear):
        return 1.
    spare=max(0,target-already)
    k=max(0,len(clear)-spare-1)
    return float(np.partition(clear,k)[k])


def task_shifts(rows,negatives,forced):
    train=negatives[np.isfinite(negatives)&~forced]
    reference=float(np.quantile(train,.87))
    shifts={}
    tasks=np.array([r["task"] for r in rows])
    for t in set(tasks):
        local=negatives[(tasks==t)&np.isfinite(negatives)&~forced]
        if len(local)>=6:
            shifts[t]=float((np.quantile(local,.87)-reference)*len(local)/(len(local)+TASK_SHRINK))
    return shifts


def with_shifts(metric,score,shifts):
    return score-np.array([shifts.get(r["task"],0.) for r in metric.rows],dtype=np.float32)[:,None]


def utility(summary):
    row=summary["all"]
    near=row["near"]/row["events"]
    early=row["early"]/row["events"]
    false=summary["off"]["alarmed"]/summary["off"]["trajectories"]
    success=summary["success"]["near"]/max(1,summary["success"]["events"])
    return .53*near+.40*early+.07*success-2.6*max(false-.139,0.)


def blend_trial(bank,metric,submetrics,ix,base,recipe):
    score=sum_scores(bank,recipe)
    ranking=[]
    for subset,m in zip(ix,submetrics,strict=True):
        values=score[subset,:m.width]
        fallback=base[subset,:m.width]
        neg=m.negative_max(values)
        forced=(fallback&m.clean).any(axis=1)
        candidate=[]
        for alpha in (.10,.125,.145):
            c=cutoff_joint(neg,forced,alpha)
            candidate.append(utility(m.score((values>c)|fallback)))
        ranking.append(np.mean(candidate))
    return float(np.mean(ranking))


def shortlist(metric,bank,base,model_names):
    ids=[np.array([i for i,r in enumerate(metric.rows) if r["fold"]==k]) for k in range(3)]
    sub=[Windows([metric.rows[i] for i in idx]) for idx in ids]
    solo=[]
    def estimate(recipe):
        return blend_trial(bank,metric,sub,ids,base,recipe)
    for name in model_names:
        best=max((estimate([(name,f,1.)]),[(name,f,1.)]) for f in FORMULAS)
        solo.append(best)
    solo.sort(reverse=True)
    select=solo[:8]
    options=solo.copy()
    for a,b in itertools.combinations(select,2):
        for ratio in (.3,.5,.7):
            mix=[(*a[1][0][:2],ratio),(*b[1][0][:2],1.-ratio)]
            options.append((estimate(mix),mix))
    for pool in itertools.combinations(select[:6],3):
        mix=[(*entry[1][0][:2],1./3.) for entry in pool]
        options.append((estimate(mix),mix))
    top=sorted(options,reverse=True)[:16]
    # An earlier prospective head may add independent information.
    for _,mix in top[:4]:
        for ratio in (.10,.20,.32):
            cand=[(tag,f,w*(1-ratio)) for tag,f,w in mix]+[("v2","timing",ratio)]
            top.append((estimate(cand),cand))
    return sorted(top,reverse=True),ids,sub


def aggregate(arrays):
    values={"off":{"trajectories":0,"alarmed":0},
            "all":{"near":0,"early":0,"events":0},"success":{"near":0,"events":0}}
    for report in arrays:
        for group,count in values.items():
            for key in count:
                count[key]+=report[group][key]
    return values


def evaluate_internal(metric,bank,base,recipe,groups,sub,kind,alpha):
    score=sum_scores(bank,recipe)
    negative=metric.negative_max(score)
    forced=(base&metric.clean).any(axis=1)
    report=[]
    for cut_ids,m in zip(groups,sub,strict=True):
        fit=np.ones(len(metric.rows),bool)
        fit[cut_ids]=False
        shifts=task_shifts([row for i,row in enumerate(metric.rows) if fit[i]],negative[fit],forced[fit]) if kind=="task" else {}
        transformed=with_shifts(metric,score,shifts)
        threshold=cutoff_joint(metric.negative_max(transformed)[fit],forced[fit],alpha)
        high=(transformed[cut_ids,:m.width]>threshold)|base[cut_ids,:m.width]
        report.append(m.score(high))
    final=aggregate(report)
    return utility(final),final


def choose(metric,bank,base,model_names):
    board,groups,sub=shortlist(metric,bank,base,model_names)
    rows=[]
    for rank,mix in board[:15]:
        for method in ("global","task"):
            for budget in BUDGETS:
                quality,record=evaluate_internal(metric,bank,base,mix,groups,sub,method,budget)
                rows.append({"recipe":mix,"in_fold_rank":rank,"calibration":method,"budget":budget,
                             "internal":record,"utility":quality})
    valid=[r for r in rows if r["internal"]["off"]["alarmed"]<=.144*r["internal"]["off"]["trajectories"]]
    ranked=sorted(valid or rows,key=lambda r:r["utility"],reverse=True)
    return ranked[0],ranked[:20]


def bootstrap(metric,high):
    counts=defaultdict(lambda:np.zeros(5,dtype=int))
    at=high[metric.event_to_row]
    near=(at&metric.near).any(axis=1)
    pre=(at&metric.pre).any(axis=1)
    for event,i in enumerate(metric.event_to_row):
        row=metric.rows[i]
        counts[row["task"],row["selector"],row["layout"]][:3]+=[1,int(near[event]),int(pre[event])]
    for i,row in enumerate(metric.rows):
        counts[row["task"],row["selector"],row["layout"]][3:]+=[int(metric.clean[i].any()),int((high[i]&metric.clean[i]).any())]
    values=np.stack(list(counts.values()))
    rng=np.random.default_rng(20261202)
    boot=values[rng.integers(len(values),size=(3000,len(values)))].sum(axis=1)
    return {name:np.quantile(boot[:,a]/boot[:,b],[.025,.975]).tolist()
            for name,a,b in (("near",1,0),("early",2,0),("off_trajectory",4,3))}


def main(args):
    names=paths(args.run)
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    _,dev,raw=read_segment("oof",names)
    prior=base_state(args.v3,"oof",dev)
    bank=features(dev,raw)
    bank["v2","timing"]=legacy_state(args.v2,"oof",dev)["flexible"][0]
    selected,leaderboard=choose(dev,bank,prior,names)
    mix=selected["recipe"]
    core={tag:names[tag] for tag,_,_ in mix if tag!="v2"}
    if selected["calibration"]=="task":
        raw_dev=dev.negative_max(sum_scores(bank,mix))
        shifts=task_shifts(dev.rows,raw_dev,(prior&dev.clean).any(axis=1))
    else:
        shifts={}
    _,cal,raw=read_segment("cal",core)
    active=base_state(args.v3,"cal",cal)
    calbank=features(cal,raw)
    if any(tag=="v2" for tag,_,_ in mix):
        calbank["v2","timing"]=legacy_state(args.v2,"cal",cal)["flexible"][0]
    calvalue=with_shifts(cal,sum_scores(calbank,mix),shifts)
    threshold=cutoff_joint(cal.negative_max(calvalue),(active&cal.clean).any(axis=1),selected["budget"])
    policy={"recipe":mix,"hashes":{tag:sha256((root/f"{tag}.pt").read_bytes()).hexdigest() for tag,root in core.items()},
            "threshold":threshold,"phase_adjustment":shifts,"selection":selected,"leaderboard":leaderboard,
            "calibration":cal.score((calvalue>threshold)|active)}
    write_json(out/"frozen-onset.json",policy)
    print("Frozen candidate",mix,"threshold",threshold,"selection",selected,flush=True)
    rows,test,raw=read_segment("val",core)
    old=legacy_state(args.v2,"val",test)
    valbank=features(test,raw)
    valbank["v2","timing"]=old["flexible"][0]
    active=base_state(args.v3,"val",test)
    val=with_shifts(test,sum_scores(valbank,mix),shifts)
    forecast=val>threshold
    combined=forecast|active
    report=test.score(combined,detail=True)
    details=report.pop("details")
    for i,record in enumerate(details):
        count=len(record["frames"])
        record["onset_score"]=val[i,:count].tolist()
        record["onset_alarm"]=forecast[i,:count].tolist()
        record["v3_alarm"]=active[i,:count].tolist()
        row=rows[i]
        record.update(clock=row["clocks"],events=row["events"],task=row["task"],
                      selector=row["selector"],layout=row["layout"],status=row["status"],success=row["success"])
    with gzip.open(out/"validation-onset-scores.jsonl.gz","wt") as f:
        for record in details:
            f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
    results={"joint":report,"v4_only":test.score(forecast),"v3":test.score(active),
             **{f"v2_{tag}":test.score(score>cut) for tag,(score,cut) in old.items()},
             "layout_bootstrap_ci95":bootstrap(test,combined)}
    write_json(out/"onset-results.json",results)
    for mode in ("v3","v2_flexible","v4_only","joint"):
        print(mode,{k:results[mode][k] for k in ("all","success","confirmed_success","off","passes_goal")},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",nargs="+",type=Path,required=True)
    for k in ("v2","v3","out"):p.add_argument(f"--{k}",type=Path,required=True)
    main(p.parse_args())
