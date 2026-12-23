from phaseX import *
Z=X/'paths';Z.mkdir(exist_ok=True)
def cut(p,donor,k,g,parent):
 q=copy.deepcopy(p);b=q.b;r=q.bank
 if k in ('reg','slow','fast'):
  names=dict(reg=['fast','mid','long','pending','innovation'],fast=['fast'],slow=['transition'])[k]
  for name in names:setattr(b.reg,name,getattr(donor.b.reg,name).copy())
  if k=='reg':b.net.z[R]=donor.b.net.z[R]
 if k=='episodic':b.mem.n=0
 if k=='memory':q.bank=copy.deepcopy(donor.bank)
 if k=='loss':r.loss=parent.bank.loss.copy()
 if k=='parameters':b.world=copy.deepcopy(parent.b.world);b.reg.transition=parent.b.reg.transition.copy()
 if k=='core':b.core.fill(0)
 if k=='permute' or k=='partial':
  order=g.permutation(len(r.x)) if k=='permute' else np.r_[0:144,180:len(r.x)]
  for name in ['x','drift','act','y','ids']:setattr(r,name,[getattr(r,name)[j] for j in order])
 if k=='noRecord':
  b.mem.n=0
  for name in ['x','drift','act','y','ids']:setattr(r,name,[])
  r.cut=None;r.active=None
 return q
def stream(q,cases,k):
 res=[]
 for j,(pair,frames) in enumerate(cases):
  o,args=signals(q,pair);b=q.b;a=o[5]
  r=dict(pred=args[2],a=a,score=o[4]['score'],att=b.attention,reg=args[1],retrieved=b.retrieved,vision=b.net.z[0].copy(),mem=b.mem.keys[-1].copy(),token=b.symbol)
  # same exogenous feedback policy on every path, local decisions remain proposals
  y=advance(q,o,j%5,frames[j%5],j)
  if k=='core':b.core.fill(0)
  r.update(y=y,world=b.world.weights.copy().ravel()[:40],err=np.mean((args[2][j%5]-y)**2),memoryNorm=np.linalg.norm(b.mem.keys),transition=b.reg.transition.copy())
  res.append(r)
 return res
def pathways(parent,n,s):
 cases=[];ps=[starting(n,i,parent) for i in range(3)]
 for j in range(6):
  w,pair=world(s,2000+j,j%4);cases.append((pair,[w.apply(a) for a in range(5)]))
 rows=[];g=np.random.default_rng([s,133])
 for i,p in enumerate(ps):
  outp={}
  for k in ('full','reg','slow','fast','episodic','memory','loss','parameters','core','permute','partial','noRecord'):
   q=cut(p,ps[(i+1)%3],k,g,parent)
   outp[k]=stream(q,cases,k)
  # identical experiences, changed global seed, in-memory restart
  np.random.seed(s+33);twin=reload9(checkpoint(p),parent)
  assert encode(outp['full'])==encode(stream(twin,cases,'full'))
  rows.append(outp)
 return dict(n=n,rows=rows,seed=s,llm=len(blocked)),[]
if __name__=='__main__':
 if 'freeze' in sys.argv:
  put('pathsX.json',dict(code=sha(root/'pathsX.py'),design='IX end disposable interventions; six aligned observations, common motor probes 0,1,2,3,4,0, no selector override in active runs. Primary nonTie only first step; later proposals secondary.'))
 else:
  assert read('pathsX.json')['code']==sha(root/'pathsX.py')
  run(Z,pathways)

