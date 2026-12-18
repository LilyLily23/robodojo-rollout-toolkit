from full import *
def one(pair):
 ep,path=pair
 es=ep['events']; task=ep['task']; indexes=[x['a'] for x in es]
 with np.load(path.parent/'objstate.npz') as data:
  if task=='make_kong':
   q=data['rigid_quat'][:,21]; p=data['rigid_pos'][:,21]
   return (ep['id'],ep['success'],indexes,p[-1].round(3).tolist(),q[-1].round(3).tolist(),round(float(p[:,2].max()),2),
           [(i,p[i].round(3).tolist(),q[i].round(2).tolist()) for i in [341,350,359,368,380] if i<len(q)])
  name=json.loads(str(data['garment_names']))[0]
  asset=int(name.rsplit('/',1)[1].split('_')[-2])
  ids=read(ASSETS/f'{asset:05}'/'metadata.json')['passive']['functional']
  samples=data['garment_0_points']
  keys={name:samples[:,meta['id']].mean(axis=1) for name,meta in ids.items() if meta.get('id')}
  axes=Rotation.from_quat(data['garment_root'][0,0,3:],scalar_first=True).as_matrix()
  lf=(keys['left_hem']-keys['left_shoulder'])@axes
  rt=(keys['right_hem']-keys['right_shoulder'])@axes
  a=keys['left_hem']-keys['right_hem']; b=keys['left_shoulder']-keys['right_shoulder']
  angle=(a*b).sum(axis=1)/(norm(a)*norm(b)+1e-6)
  err=norm(lf[:,:2]).clip(0,1)+norm(rt[:,:2]).clip(0,1)
  metrics=np.column_stack((lf[:,1],rt[:,1],angle,err))
  return(ep['id'],ep['success'],indexes,[(i,*np.median(metrics[min(i,len(samples)-5):min(i+5,len(samples))],axis=0).round(2)) for i in [248,270,284,425,495]])
if __name__=='__main__':
 sampled=[e for e in read(OLD)['episodes'] if e['task'] in ('make_kong','fold_clothes')]
 paths={id_for(p):p for p in ROOT.glob('data/farm_clean_r1/*/selector*/layout*/episode.json')}
 with ProcessPoolExecutor(max_workers=9) as p:
  items=list(p.map(one,[(e,paths[e['id']]) for e in sampled]))
 for r in items:
  print(r[0],r[1],r[2],str(r[3:]).replace('np.float64(', '(').replace('np.float32(', '('))
