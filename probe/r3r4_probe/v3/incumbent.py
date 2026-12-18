"""Recompute the original SAFE-LSTM alarms under the strict interval metric."""

import argparse
import json
from pathlib import Path

import torch

from cache_layers import DELIVERY
from adaptive import OnlineProbe
from interval import IntervalMetric
from prepare import write_json


def run(cache,baseline,out):
    torch.set_num_threads(1)
    rows=[r for r in json.loads((cache/"manifest.json").read_text())["episodes"] if r["fold"]==-1]
    points=json.loads((baseline/"results.json").read_text())["models"]["SAFE-LSTM"]["event_operating_points"]
    values=[]
    for row in rows:
        folder=DELIVERY/"raw"/f"round-{row['round']:02d}"/row["task"]/f"selector{row['selector']}"/f"layout{row['layout']}"
        probe=OnlineProbe(baseline/"SAFE-LSTM.pt",row["task"])
        values.append([probe.score(folder/f"probe/hidden/query-{i:06d}/arrays.npz",step)["risk"]["a50"]
                       for i,step in enumerate(row["clocks"])])
    metric=IntervalMetric(rows)
    output={str(n):metric.summarize(values,points[f"a50@{n}"]["calibration"]["value"]) for n in (10,20)}
    write_json(out,output)
    for n,r in output.items():
        print(n,{k:r[k] for k in ("all","success","confirmed_success","off_event")},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--baseline",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    run(a.cache,a.baseline,a.out)
