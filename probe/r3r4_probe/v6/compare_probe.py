"""Compare query-clock releases on identical episodes, events, and layout groups."""

import argparse
from pathlib import Path

import numpy as np

from train_probe import Windows, write_json
from onset_select import read
from probe_select import counts, summary


def compare(candidate, baseline):
    rows = read(candidate)
    base = {r["id"]: r for r in read(baseline)}
    metric = Windows(rows)
    q = metric.pack([r["alarm"] for r in rows]).astype(bool)
    v = metric.pack([base[r["id"]]["alarms"] for r in rows]).astype(bool)
    groups = sorted({(r["task"],r["selector"],r["layout"]) for r in rows})
    label = {key:i for i,key in enumerate(groups)}
    indices = np.asarray([label[r["task"],r["selector"],r["layout"]] for r in rows])
    event_group = indices[metric.event_to_row]
    denom = np.stack((np.bincount(event_group,minlength=len(groups)),)*3 +
                     (np.bincount(indices,weights=metric.clean.any(1),minlength=len(groups)),),axis=-1)
    differences = []
    discord = {}
    for i,(name,mask) in enumerate((("near",metric.near),("early",metric.pre),("active",metric.during),("off",metric.clean))):
        if name == "off":
            n = (q&mask).any(1)
            p = (v&mask).any(1)
            group = indices
        else:
            n = (q[metric.event_to_row]&mask).any(1)
            p = (v[metric.event_to_row]&mask).any(1)
            group = event_group
        difference = n.astype(int)-p.astype(int)
        differences.append(np.bincount(group,weights=difference,minlength=len(groups)))
        discord[name] = {"candidate_only":int((n&~p).sum()),"baseline_only":int((p&~n).sum()),"both":int((n&p).sum())}
    differences = np.stack(differences,axis=-1)
    rng = np.random.default_rng(20261202)
    sample = rng.integers(len(groups),size=(5000,len(groups)))
    total = differences[sample].sum(1)
    sizes = denom[sample].sum(1).clip(1)
    bounds = np.quantile(total/sizes,[.025,.975],axis=0).T
    output = {"candidate":summary(counts(metric,q)),"baseline":summary(counts(metric,v)),"groups":len(groups),"discordant":discord,
              "paired_layout_delta_ci95":dict(zip(discord,bounds.tolist(),strict=True))}
    for row in rows:
        old = base[row["id"]]
        for key in ("query_frames","events"):
            prior = "frames" if key == "query_frames" and "query_frames" not in old else key
            if prior in old and row[key] != old[prior]:
                raise ValueError(f"Probe alignment changed for {row['id']}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate","baseline","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    a = parser.parse_args()
    write_json(a.out,compare(a.candidate,a.baseline))
