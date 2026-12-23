from run13 import *
from routerXI import risk,alternative
from phaseX import advance,world,sight
def predictions(p,m,r,o):
 base=o[4]['pred'];reg=o[0].reg.project()
 z=m.predict(o[1],reg,base);u=r.input(o[1],reg,z[0])
 return np.stack([base,alternative(p.bank,o[1],o[2]),base+z[1]]),u,z
def unseen(p,m,r,s):
 rows=[]
 for t in range(8):
  lab,pair=world(s,700+t,t%4)
  o=p.observe(pair,True);pred,u,z=predictions(p,m,r,o)
  k,f=r.decision(u,'full')
  y=np.stack([sight(lab.apply(a))[:2]-o[1][:2] for a in range(5)])
  rows.append(dict(k=k,f=f,y=y,pred=pred,u=u,loss=risk(pred[k],y).mean()))
 return rows
def probes(n,s,parent):
 rec=load13('rest',n);pop=subject(n,parent);outcomes=[];paths=[]
 for i,log in enumerate(rec['logs']):
  a=log['A']
  if not a['requests']:outcomes.append(None);continue
  t,op,choice,query=a['requests'][0]
  p=reload9((Z13/f'rest-{n}-{i}.zip').read_bytes(),parent)
  m,r=pop[i][1:3];r.W=np.array(a['W'])
  result=dict(request=a['requests'][0],before=unseen(p,m,r,s))
  for k,action in dict(own=choice,random=int(np.random.default_rng([s,i,45]).integers(5)),fixed=0,assigned=(s+i)%5).items():
   q,b,c=copy.deepcopy((p,m,r));lab,pair=world(s,500,0)
   o=q.observe(pair);pred,u,z=predictions(q,b,c,o)
   ix,f=c.decision(u,'full');frame=lab.apply(action)
   y=advance(q,o,action,frame,0);loss=risk(pred[:,action],y)
   c.update(u,loss);b.update(z,action,y,pred[0],[0,0])
   result[k]=dict(action=action,inputs=pair,frame=frame,pred=pred,f=f,method=ix,u=u,y=y,loss=loss,router=vars(c),predictor=vars(b),after=unseen(q,b,c,s))
   if k=='own':
    path=Z13/f'practice-{n}-{i}.zip'
    with path.open('xb') as file:file.write(checkpoint(q))
    paths.append(path)
  outcomes.append(result)
 save13('probe',n,outcomes,paths)
if __name__=='__main__':
 lock,cfg,parent=startup()
 for n,s in zip(cfg['parents'],cfg['seeds']):
  coreGuard()
  if (Z13/f'probe-{n}.json').exists():load13('probe',n);continue
  probes(n,s,parent);print(n,flush=True)
