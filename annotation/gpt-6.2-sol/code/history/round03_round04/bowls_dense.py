from bowls_review import *
from audit import detail
import sys
from pathlib import Path
# Wide view identifies first sustained failed manipulation, drop or late settling.
jobs={1:[289,489],30:[150,530],44:[79,280],52:[291,575],53:[175,432],74:[174,530],108:[558,799],119:[297],120:[344,410],123:[575],129:[185,530],161:[322],176:[505,583],185:[497],189:[469],195:[150,786],204:[738],213:[285,788],242:[254,742],249:[573],253:[354],273:[574],302:[742,800],303:[323,786],304:[200,530],305:[277,490],314:[576],315:[465,751],321:[578],325:[355,728]}
if __name__=='__main__':
 if len(sys.argv)>1: jobs={int(k):v for k,v in json.loads(Path(sys.argv[1]).read_text()).items()}
 with ProcessPoolExecutor(max_workers=7) as pool:
  result=pool.map(detail,[(dict(E[k],audit=f'{k:03}'),fs) for k,fs in jobs.items()])
  rows=[r for seq in result for r in seq]
 for i in range(0,len(rows),6):
  a=rows[i:i+6]
  w,h=a[0].size
  out=Image.new('RGB',(w*2,h*((len(a)+1)//2)), '#17242b')
  for j,row in enumerate(a):out.paste(row,((j%2)*w,(j//2)*h))
  out.save(D/f'{"dense" if len(sys.argv)==1 else "extra"}_{i//6:02}.jpg',quality=91)
