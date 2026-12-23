from phaseX import *
def statsOnly(n,s):
 d,_=load9(n);g=np.random.default_rng([s,412])
 banks=[]
 for i in range(3):
  with zipfile.ZipFile(out/f'{n}-{i}-108.zip') as f:b=json.loads(f.read('bank'))
  cut=b['cut'][2]
  x,act,target,last=map(np.array,[b['x'],b['act'],b['y'],b['drift']])
  ix=5*(x[:,2]>cut)+act
  banks.append([np.bincount(ix,minlength=10),np.stack([np.bincount(ix,weights=v,minlength=10) for v in (target-last).T],1)])
 # exact rendered common motor samples, stored shared sufficient statistics, no core simulation
 obs=[]
 for k in range(4024):
  lab,pair=world(s,3000+k,0);a=int(g.integers(5))
  u=sight(pair[1]);r=sight(lab.apply(a))[:2]-2*u[:2]+sight(pair[0])[:2]
  obs.append([int(u[2]>cut)*5+a,*r])
 held=[(sight(pair[1]),sight(pair[0]),y) for pair,y in fresh(s)]
 early=np.array([features(v['probes'][0])['bias'] for v in d['data']])
 scores={}
 for length in [72,256,1024,4096]:
  extra=np.zeros((10,2));count=np.zeros(10)
  for ix,x,y in obs[:length-72]:count[ix]+=1;extra[ix]+=[x,y]
  mean=np.array([(val+extra)/(size+count)[:,None] for size,val in banks])
  pred=np.stack([mean[:,5*int(u[2]>cut)+np.arange(5)]+u[:2]-old[:2] for u,old,y in held],1)
  residual=pred-np.array([y for _,_,y in held])
  scores[str(length)]=dict(match=match(early,residual.mean(1)),dist=np.mean((pred-np.roll(pred,1,0))**2),mse=np.mean(residual**2),mean=mean,count=count)
 return dict(scores=scores,extra=obs)
if __name__=='__main__':
 if 'freeze' in sys.argv:
  put('limitsX.json',dict(code=sha(root/'limitsX.py'),design='IX winning sufficient statistic only. Same random motor suffix under shared rendered world, 72->4096. No subject rollout. Independent seed streams.'))
 else:
  assert read('limitsX.json')['code']==sha(root/'limitsX.py')
  cfg=read('PROTOCOL_X.json');p=X/'stats';p.mkdir(exist_ok=True)
  for n,s in zip(cfg['parents'],cfg['seeds']):
   control()
   if (p/f'{n}.json').exists():readX(p,n);continue
   writeX(p,n,statsOnly(n,s),[])

