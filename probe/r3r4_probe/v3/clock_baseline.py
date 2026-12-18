"""Check how much interval signal is available from task and elapsed time alone."""

import argparse
import json
from pathlib import Path

import numpy as np

from interval import IntervalMetric, intervals, observed_clean
from cache_layers import DELIVERY
from prepare import layout_key, write_json


def fit(rows,shrink=6.):
    names=sorted({r["task"] for r in rows})
    limit=26
    index={task:i for i,task in enumerate(names)}
    positives=np.zeros((len(names),limit))
    negatives=np.zeros_like(positives)
    for row in rows:
        seg=intervals(row)
        q=np.asarray(row["clocks"])//50
        active=seg.any(axis=0)
        clean=observed_clean(row,seg)
        # These weak control windows follow the same training augmentation as the neural models.
        good_empty=not len(seg) and row["status"]=="automatic" and row["success"]
        w={"labeled":1.,"automatic":.65,"pending":.3}[row["status"]]
        k=index[row["task"]]
        positives[k,q]+=active*w
        negatives[k,q]+=clean*w+(.12 if good_empty else 0.)
    total=positives+negatives
    prior=positives.sum()/total.sum()
    return index,(positives+prior*shrink)/(total+shrink)


def predict(data,rows):
    index,prob=data
    return [prob[index[r["task"]],np.asarray(r["clocks"])//50] for r in rows]


def main(cache,assignment,run):
    meta=json.loads((cache/"manifest.json").read_text())["episodes"]
    split=json.loads(assignment.read_text())
    groups=[{tuple(key) for key in split[name]} for name in ("fit","calibration","validation")]
    if any(groups[i]&groups[j] for i,j in ((0,1),(0,2),(1,2))):
        raise ValueError("Clock baseline has overlapping group assignments")
    train,cal,test=[[r for r in meta if layout_key(r) in keys] for keys in groups]
    dev=[]
    for fold in range(3):
        a,b=[[r for r in train if (r["fold"]==fold)==selection] for selection in (False,True)]
        metric=IntervalMetric(b)
        dev.append(metric.development(predict(fit(a),b)))
    learned=fit(train)
    cm=IntervalMetric(cal)
    scores=predict(learned,cal)
    cutoff=cm.cutoff(cm.maxima(scores)[0],.14,corr=True)
    result=IntervalMetric(test).summarize(predict(learned,test),cutoff)
    write_json(run/"clock-only.json",{"OOF":dev,"cutoff":cutoff,"validation":result})
    print({key:result[key] for key in ("all","success","confirmed","off_event")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--assignment",type=Path,default=DELIVERY.parent/"Probe_WS/r3r4_probe/v2/release/base/assignment.json")
    a=p.parse_args()
    main(a.cache,a.assignment,a.run)
