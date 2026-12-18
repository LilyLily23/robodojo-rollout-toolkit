"""Event-level interval recall and episode-level off-event alarm measurements."""

from collections import Counter
from math import ceil

import numpy as np


def intervals(row):
    q = np.asarray(row["clocks"])
    segments = np.asarray([(q >= e["a"]) & (q < (e["b"] if e["b"] is not None else row["steps"]+1))
                           for e in row["events"]], dtype=bool).reshape(-1, len(q))
    return segments


def observed_clean(row, segments=None):
    segments = intervals(row) if segments is None else segments
    if len(segments) or row["status"] == "labeled" or row.get("training_visual_clean"):
        return ~segments.any(axis=0)
    return np.zeros(len(row["clocks"]), dtype=bool)


class IntervalMetric:
    def __init__(self, rows):
        self.rows = rows
        self.t = max(len(r["clocks"]) for r in rows)
        n = len(rows)
        self.clean = np.zeros((n,self.t),dtype=bool)
        self.valid = np.zeros((n,self.t),dtype=bool)
        self.events = []
        self.event_group = []
        self.event_steps = []
        self.event_episode = []
        self.weak_empty = np.zeros((n,self.t),dtype=bool)
        tasks = sorted({r["task"] for r in rows})
        self.task = np.array([tasks.index(r["task"]) for r in rows])
        self.task_names = tasks
        self.success = np.array([r["success"] for r in rows],dtype=bool)
        self.confirmed = np.array([r["status"] == "labeled" for r in rows],dtype=bool)
        for i,row in enumerate(rows):
            seg = intervals(row)
            count = len(row["clocks"])
            self.clean[i,:count] = observed_clean(row, seg)
            self.valid[i,:count] = True
            if not len(seg) and row["status"] != "labeled":
                self.weak_empty[i,:count] = row["success"]
            for j,e in enumerate(row["events"]):
                mask = np.zeros(self.t,dtype=bool)
                mask[:count] = seg[j]
                self.events.append(mask)
                self.event_episode.append(i)
                self.event_steps.append(e["a"])
                self.event_group.append((row["success"],e["b"] is not None,row["status"]=="labeled",tasks.index(row["task"])))
        self.events = np.asarray(self.events,dtype=bool).reshape(-1,self.t)
        self.event_episode = np.asarray(self.event_episode,dtype=int)
        self.event_steps = np.asarray(self.event_steps,dtype=int)
        self.event_group = np.asarray(self.event_group,dtype=int).reshape(-1,4)

    def padded(self,scores):
        if isinstance(scores,np.ndarray) and scores.shape == self.clean.shape:
            return scores
        out=np.zeros(self.clean.shape,dtype=np.float32)
        for i,(row,value) in enumerate(zip(self.rows,scores,strict=True)):
            if len(row["clocks"])!=len(value):
                raise ValueError(f"Unexpected score count for {row['id']}")
            out[i,:len(value)]=value
        return out

    def maxima(self,scores):
        scores=self.padded(scores)
        return (np.where(self.clean,scores,-np.inf).max(axis=1),
                np.where(self.events,scores[self.event_episode],-np.inf).max(axis=1))

    @staticmethod
    def cutoff(maximum,budget,corr=False):
        x=np.asarray(maximum)[np.isfinite(maximum)]
        if not len(x):
            raise ValueError("No negative episode windows")
        k=ceil((len(x) + int(corr))*(1-budget))
        return float(np.partition(x,k-1)[k-1]) if k<=len(x) else float(np.nextafter(x.max(),np.inf))

    def development(self,scores):
        clean,ev=self.maxima(scores)
        success=self.event_group[:,0].astype(bool)
        rows=[]
        for alpha in (.08,.11,.14,.17):
            c=self.cutoff(clean,alpha)
            hit=ev>c
            rates=[hit[self.event_group[:,3]==t].mean() for t in np.unique(self.event_group[:,3])]
            overall=float(hit.mean())
            recovered=float(hit[success].mean()) if success.any() else 0.
            rows.append((.44*overall+.46*recovered+.10*float(np.mean(rates)),overall,recovered))
        return {"quality":float(np.mean([r[0] for r in rows])),
                "at14_all":rows[2][1],"at14_success":rows[2][2],
                "at17_all":rows[3][1],"at17_success":rows[3][2]}

    def summarize(self,scores,cutoff,detail=False):
        scores=self.padded(scores)
        high=(scores>cutoff)&self.valid
        rising=high&~np.c_[np.zeros(len(high),dtype=bool),high[:,:-1]]
        event_high=high[self.event_episode]&self.events
        event_new=(rising[self.event_episode]&self.events).any(axis=1)
        hit=event_high.any(axis=1)
        first=event_high.argmax(axis=1)
        late=[]
        for i,flag in enumerate(hit):
            if flag:
                late.append(self.rows[self.event_episode[i]]["clocks"][first[i]]-int(self.event_steps[i]))
        event_groups={"all":np.ones(len(hit),bool),"success":self.event_group[:,0]>0,
                      "has_b":self.event_group[:,1]>0,"no_b":self.event_group[:,1]==0,
                      "confirmed":self.event_group[:,2]>0,
                      "confirmed_success":(self.event_group[:,0]>0)&(self.event_group[:,2]>0)}
        event_groups.update({task:self.event_group[:,3]==i for i,task in enumerate(self.task_names)})
        result={name:{"hits":int(hit[mask].sum()),"events":int(mask.sum()),"fresh":int(event_new[mask].sum()),
                      "observable":int(self.events[mask].any(axis=1).sum())} for name,mask in event_groups.items()}
        off=(high&self.clean).any(axis=1)
        clean=self.clean.any(axis=1)
        extra=(high&self.weak_empty).any(axis=1)
        result["off_event"]={"episodes":int(clean.sum()),"alarms":int(off.sum()),
                             "video_confirmed_episodes":int((clean&self.confirmed).sum()),
                             "video_confirmed_alarms":int((off&self.confirmed).sum()),
                             "weak_empty_success_episodes":int(self.weak_empty.any(axis=1).sum()),
                             "weak_empty_success_alarms":int(extra.sum())}
        recovered=still_high=0
        for i,row in enumerate(self.rows):
            q=np.asarray(row["clocks"])
            for event in row["events"]:
                if event["b"] is None:
                    continue
                b=event["b"]
                outside=np.flatnonzero((q>=b)&(q<b+50)&self.clean[i,:len(q)])
                if len(outside):
                    recovered+=1
                    still_high+=bool(high[i,outside[0]])
        result["first_query_after_b"]={"events_with_clean_query":recovered,"still_high":still_high}
        result["median_delay"]=float(np.median(late)) if late else None
        result["passes_goal"]=bool(result["all"]["hits"]>=.80*result["all"]["events"] and
                                   result["success"]["hits"]>=.55*result["success"]["events"] and
                                   off.sum()<=.15*clean.sum())
        if detail:
            result["per_episode"]=[{"id":r["id"],"clock":r["clocks"],"scores":scores[i,:len(r["clocks"])].tolist(),
                                    "events":r["events"],"success":r["success"],"status":r["status"],
                                    "off_event":bool(off[i])} for i,r in enumerate(self.rows)]
        return result
