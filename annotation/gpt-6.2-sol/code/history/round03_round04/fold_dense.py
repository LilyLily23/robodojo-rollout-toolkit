from fold_visual import *
from audit import detail, pages
from itertools import chain

CASES={
 '3-0-29':[260,445], '3-0-37':[266,455],
 '3-1-21':[257], '3-1-26':[265,465], '3-1-50':[266,452],
 '3-2-18':[262,404], '3-2-43':[262,405],
 '4-0-6':[262,279], '4-0-31':[260], '4-0-33':[260],
 '4-0-48':[262], '4-1-5':[270,436], '4-1-16':[253,472],
 '4-1-39':[259], '4-1-40':[257], '4-2-7':[263],
 '4-2-21':[262,474], '4-2-30':[269,472], '4-2-39':[268,474],
 '3-0-8':[59,154,251], '4-1-1':[90,162,251,425], '4-0-50':[160,251,453],
}
if __name__=='__main__':
    inputs=[]
    for e in EPISODES:
        key=f"{e['round']}-{e['selector']}-{e['layout']}"
        if key in CASES:
            inputs.append((dict(e,audit=key),CASES[key]))
    with ProcessPoolExecutor(max_workers=6) as p:
        out=list(chain.from_iterable(p.map(detail,inputs)))
    pages(out,'fold_again',6,col=2)
