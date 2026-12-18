from bowls12 import *
from audit import detail
from itertools import chain

jobs={
28:[160,254,407],46:[263,318],87:[156,230,612],111:[646,664],140:[142,203,356],156:[522,636,764],
176:[608,622,636],184:[347,458,585,687],185:[173,510],193:[160,279,407],209:[198,731],
286:[248,279,396],296:[259,286,306],297:[283,474,580],312:[135,423,534],317:[272,498],319:[248,372,560,662],326:[122,248,498],329:[222,490,560]}
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=5) as pool:
  rows=list(chain.from_iterable(pool.map(detail,[(dict(E[i],audit=f'{i:03}'),fs) for i,fs in jobs.items()])))
 for k in range(0,len(rows),6):
  a=rows[k:k+6]
  w,h=a[0].size
  out=Image.new('RGB',(w*2,h*((len(a)+1)//2)), '#17242b')
  for j,row in enumerate(a):out.paste(row,((j%2)*w,(j//2)*h))
  out.save(D/f'dense_{k//6:02}.jpg',quality=90)
