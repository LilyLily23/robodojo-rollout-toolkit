from bowls12 import *
from audit import detail
from itertools import chain

jobs={28:[220,320],46:[338,355],87:[300,366,394],156:[510],176:[703],184:[330],185:[210,228,252],193:[410,424],209:[217,230,690,710],286:[310,330,355],296:[298,311],297:[607,636],312:[548],319:[257],329:[517,535]}
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=5) as pool:
  rows=list(chain.from_iterable(pool.map(detail,[(dict(E[i],audit=f'{i:03}'),fs) for i,fs in jobs.items()])))
 for k in range(0,len(rows),6):
  a=rows[k:k+6]
  w,h=a[0].size
  out=Image.new('RGB',(w*2,h*((len(a)+1)//2)), '#17242b')
  for j,row in enumerate(a):out.paste(row,((j%2)*w,(j//2)*h))
  out.save(D/f'extra_{k//6:02}.jpg',quality=90)
