"""Compare the frozen fusion against V4 at its original and matched calibration budgets."""

import json

import numpy as np

from search_probe import TIE, Metrics, arguments, cutoff_joint, panel, read, summary


KEYS=('near','early','wide','wide_early','active')


def paired(panel, candidate, baseline):
    rows=panel.rows
    groups={k:i for i,k in enumerate(sorted({(r['task'],r['selector'],r['layout']) for r in rows}))}
    ids=np.asarray([groups[r['task'],r['selector'],r['layout']] for r in rows])
    event_group=ids[panel.indices]
    def hits(flag):
        return (panel.masks&flag[panel.indices,None,:]).any(-1), (flag&panel.clean).any(1)
    c,cf=hits(candidate); r,rf=hits(baseline)
    rng=np.random.default_rng(30493)
    samples=rng.integers(len(groups),size=(3000,len(groups)))
    data={}
    for name,first,second,group,mat in (*[(k,a,b,event_group,np.ones(len(c),bool)) for k,a,b in zip(KEYS,c.T,r.T,strict=True)],
                                      ('off',cf,rf,ids,panel.known)):
        d=np.bincount(group,weights=first.astype(int)-second,minlength=len(groups))[samples].sum(1)
        n=np.bincount(group,weights=mat,minlength=len(groups))[samples].sum(1)
        interval=np.quantile(d[n>0]/n[n>0],[.025,.975])
        data[name]={'gained':int((first&~second).sum()),'lost':int((second&~first).sum()),'delta95':interval.tolist()}
    return data


def main(args):
    root=args.out
    frozen=json.loads((root/'frozen.json').read_text()); v4=json.loads((args.v4/'frozen-onset.json').read_text())
    cal=panel(args,'cal',v4); val=panel(args,'val',v4)
    cm,_,cq,cs,c_orig=cal
    cal_iv=cs>np.float32(c_orig)+TIE
    cut=cutoff_joint(cm.negative(cq),(cal_iv&cm.clean).any(1),frozen['budget'])
    m,w,q,s,v3_cut=val
    reference=(((q>np.float32(cut)+TIE)|(s>np.float32(v3_cut)+TIE))&m.valid)
    baseline={r['id']:r['alarms'] for r in read(args.v4/'validation-onset-scores.jsonl.gz')}
    fusion={r['id']:r['alarm'] for r in read(root/'validation-queries.jsonl.gz')}
    original=w.pack([baseline[r['id']] for r in m.rows]).astype(bool)
    adaptive=w.pack([fusion[r['id']] for r in m.rows]).astype(bool)
    out={'v4_matched_calibration_budget':frozen['budget'],'v4_matched_calibration_threshold':cut,
         'v4_recalibrated':summary(m.count(reference)), 'fused_vs_original':paired(m,adaptive,original),
         'fused_vs_recalibrated':paired(m,adaptive,reference), 'by_task':{}}
    for task in sorted({r['task'] for r in m.rows}):
        keep=np.array([r['task']==task for r in m.rows]); subset=Metrics([r for r in m.rows if r['task']==task],m.valid.shape[1])
        out['by_task'][task]={'v4':summary(subset.count(original[keep])),'v4_ae':summary(subset.count(adaptive[keep]))}
    (root/'paired.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(arguments().parse_args())
