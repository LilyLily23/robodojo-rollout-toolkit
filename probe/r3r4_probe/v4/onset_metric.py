"""Event windows on the archived query clock."""
from math import ceil

import numpy as np

CONTROL_STEP_WINDOW = {"unit": "control_step", "before": 50, "after": 10}


class Windows:
    def __init__(self, rows, width=None, *, control_steps=False):
        self.rows = rows
        self.coordinate = "clock" if control_steps else "query_frames"
        self.clock = "clock" if control_steps else "clocks"
        self.onset = "a" if control_steps else "a_frame"
        self.recovery = "b" if control_steps else "b_frame"
        self.width = width or max(len(row[self.clock]) for row in rows)
        # Released training and calibration recipes use the video-frame clock.
        self.window = CONTROL_STEP_WINDOW if control_steps else {"unit": "video_frame", "before": 30, "after": 10}
        n, t = len(rows), self.width
        self.safe = np.zeros((n,t),bool)
        self.active = np.zeros_like(self.safe)
        self.clean = np.zeros_like(self.safe)
        self.weak_empty = np.zeros_like(self.safe)
        self.valid = np.zeros_like(self.safe)
        self.event_to_row = []
        self.a_frames = []
        self.post_b = []
        self.frames = np.full((n,t),-1,int)
        before,after,during = [],[],[]
        for i,row in enumerate(rows):
            raw = np.asarray(row[self.coordinate])
            length = len(raw)
            if length != len(row[self.clock]) or length > t or (np.diff(raw)<=0).any():
                raise ValueError(f"Invalid query alignment for {row['id']}")
            self.valid[i,:length] = True
            self.frames[i,:length] = raw
            self.weak_empty[i,:length] = row["success"] and not row["events"] and row["status"]!="labeled"
            for e in row["events"]:
                a,b=e[self.onset],e[self.recovery]
                pre=(raw>=a-self.window["before"])&(raw<a)
                post=(raw>=a)&(raw<=a+self.window["after"])
                live=(raw>=a)&((raw<b) if b is not None else True)
                before.append(np.pad(pre,(0,t-length)))
                after.append(np.pad(post,(0,t-length)))
                during.append(np.pad(live,(0,t-length)))
                self.safe[i,:length]|=pre|post|live
                self.active[i,:length]|=live
                self.event_to_row.append(i)
                self.a_frames.append(a)
                if b is not None:
                    self.post_b.append((i,b))
            if row["events"] or row["status"]=="labeled":
                self.clean[i,:length]=~self.safe[i,:length]
        self.event_to_row=np.asarray(self.event_to_row,dtype=int)
        self.a_frames=np.asarray(self.a_frames,dtype=int)
        self.pre=np.asarray(before,dtype=bool).reshape(-1,t)
        self.post=np.asarray(after,dtype=bool).reshape(-1,t)
        self.near=self.pre|self.post
        self.during=np.asarray(during,dtype=bool).reshape(-1,t)
        self.expanded=self.near|self.during
        per_row={"all":np.ones(n,bool),
                 "success":np.array([r["success"] for r in rows]),
                 "confirmed":np.array([r["status"]=="labeled" for r in rows])}
        per_row["confirmed_success"]=per_row["confirmed"]&per_row["success"]
        for task in {r["task"] for r in rows}:
            per_row[task]=np.array([r["task"]==task for r in rows])
        self.groups={key:value[self.event_to_row] for key,value in per_row.items()}

    def pack(self, rows):
        if isinstance(rows,np.ndarray) and rows.shape == self.valid.shape:
            return rows
        values=np.zeros(self.valid.shape,dtype=np.float32)
        for i, (r,x) in enumerate(zip(self.rows,rows,strict=True)):
            if len(x)!=len(r[self.clock]):
                raise ValueError(f"Wrong score count {r['id']}")
            values[i,:len(x)]=x
        return values

    def negative_max(self, values, base=None):
        values=self.pack(values)
        clean=self.clean
        if base is not None:
            forced=(base&clean).any(axis=1)
            clean=clean&~forced[:,None]
        return np.where(clean,values,-np.inf).max(axis=1)

    @staticmethod
    def quantile(maxima,budget,correction=True):
        x=np.asarray(maxima)[np.isfinite(maxima)]
        if not len(x):
            raise ValueError("Calibration has no clean queries")
        if budget<=0:
            return float(x.max())
        k=ceil((len(x)+int(correction))*(1-budget))
        return float(np.partition(x,k-1)[k-1]) if k<=len(x) else float(x.max())

    def score(self,high,detail=False):
        high=high&self.valid
        at=high[self.event_to_row]
        outcome={k:(mask&at).any(axis=1) for k,mask in
                 (("near",self.near),("early",self.pre),("timely",self.post),("active",self.during),("expanded",self.expanded))}
        fresh=high&~np.c_[np.zeros(len(high),bool),high[:,:-1]]
        outcome["early_new"]=(fresh[self.event_to_row]&self.pre).any(axis=1)
        eligible=self.clean.any(axis=1)
        off=(high&self.clean).any(axis=1)
        result={}
        for group,mask in self.groups.items():
            result[group]={"events":int(mask.sum()),"near_opportunity":int(self.near[mask].any(axis=1).sum()),
                           "early_opportunity":int(self.pre[mask].any(axis=1).sum()),
                           **{name:int(hit[mask].sum()) for name,hit in outcome.items()}}
        result["off"]={"trajectories":int(eligible.sum()),"alarmed":int(off.sum()),
                       "weak_empty_trajectories":int(self.weak_empty.any(axis=1).sum()),
                       "weak_empty_alarmed":int((self.weak_empty&high).any(axis=1).sum())}
        a=result["all"]
        result["passes_goal"]=bool(a["near"]>=.40*a["events"] and a["early"]>=.22*a["events"]
                                  and result["off"]["alarmed"]<=.15*result["off"]["trajectories"])
        if detail:
            seen=self.frames[self.event_to_row]
            matches=seen[self.pre&at]
            positions=np.broadcast_to(self.a_frames[:,None],self.pre.shape)[self.pre&at]
            units = "control_steps" if self.coordinate == "clock" else "frames"
            result[f"median_early_{units}"]=float(np.median(positions-matches)) if len(matches) else None
            result["details"]=[{"id":r["id"],units:r[self.coordinate],"alarms":high[i,:len(r[self.clock])].tolist()}
                               for i,r in enumerate(self.rows)]
        return result

    def assess(self, values):
        scores=self.pack(values)
        max_negative=self.negative_max(scores)
        all_rates=[]
        confirmed=self.groups["confirmed"]
        successful=self.groups["success"]
        target=self.event_to_row
        for alpha in (.07,.10,.125,.15):
            threshold=self.quantile(max_negative,alpha,correction=False)
            high=scores[target]>threshold
            early=(high&self.pre).any(axis=1)
            near=(high&self.near).any(axis=1)
            group=confirmed|successful
            local=float(near[group].mean()) if group.any() else 0.
            score=.48*near.mean()+.43*early.mean()+.09*local
            all_rates.append((float(score),float(near.mean()),float(early.mean())))
        return {"objective":float(np.mean([x[0] for x in all_rates])),
                "near_at_15pct":all_rates[-1][1],"early_at_15pct":all_rates[-1][2]}
