"""L0. Positions in continuous space. Chemical and thermal ledger, no mechanical energy model."""
from base import np
def diffuse(a,r):
 b=a.copy()
 for axis in (0,1):
  d=np.diff(a,axis=axis)*r
  if axis:b[:,:-1]+=d;b[:,1:]-=d
  else:b[:-1]+=d;b[1:]-=d
 return b
class World:
 dt=.1;reach=3.;diam=.74
 def __init__(self,n,seed,domain=0):
  self.n=n;self.m=2*n+6;self.seed=seed;self.tick=0
  self.rng=g=np.random.default_rng(seed);self.domain=domain
  self.bins=max(3,int(np.ceil(np.sqrt(self.m/4))))
  self.side=self.bins*3.;self.shape=(self.bins*2,)*2
  self.x=g.uniform(.5,self.side-.5,(self.m,2));self.v=g.normal(0,.06,self.x.shape)
  self.stock=g.uniform(1,3,self.m);self.e=g.uniform(8,11,self.m)
  self.temp=g.uniform(18,22,self.m)
  self.hp=np.ones(self.m);self.links=set();self.contacts=np.empty((0,2),int)
  self.field=g.uniform(.4,2,self.shape);self.air=g.uniform(18,21,self.shape)
  self.inflow=self.outflow=0.;self.init=self.balance();self.moves=[]
  self.sound=np.zeros((n,2));self.force=np.zeros_like(self.v)
  self.lamp=0.;self.lastCost=np.zeros(n)
 def balance(self):
  return np.array([self.e.sum()+self.temp.sum()+self.air.sum()+self.field.sum(),self.stock.sum()])
 def residual(self):return self.balance()-self.init-[self.inflow-self.outflow,0]
 def pairs(self):
  # Compact cell lists, 3x3 adjacent bins. No wrap across walls.
  b=self.bins;uv=(self.x//3).astype(int)
  ids=uv[:,0]*b+uv[:,1];order=np.argsort(ids,kind='stable')
  cnt=np.bincount(ids,minlength=b*b)
  grid=np.full((b+2,b+2,cnt.max()),-1,int)
  rank=np.arange(self.m)-np.repeat(np.cumsum(cnt)-cnt,cnt)
  grid[uv[order,0]+1,uv[order,1]+1,rank]=order
  near=np.lib.stride_tricks.sliding_window_view(grid,(3,3),axis=(0,1))[uv[:,0],uv[:,1]].reshape(self.m,-1)
  i,f=np.where(near>np.arange(self.m)[:,None]);j=near[i,f]
  d=self.x[j]-self.x[i];r=np.sqrt((d*d).sum(1));keep=r<self.reach
  return i[keep],j[keep],r[keep],d[keep]
 def tiles(self):
  return tuple(np.minimum((self.x/1.5).astype(int),self.shape[0]-1).T)
 def transfer(self,i,j,amount,reason):
  if not len(i):return
  total=np.bincount(i,amount,minlength=self.m)
  x=amount*np.minimum(1,self.stock/np.maximum(total,1e-12))[i]
  power=self.e[i]*x/(1+self.stock[i])
  for a,y in ((self.e,power),(self.stock,x)):
   np.add.at(a,i,-y);np.add.at(a,j,y)
  self.moves.extend((int(a),int(b),float(u),float(v),reason) for a,b,u,v in zip(i,j,x,power) if u>0)
 def nature(self):
  phase=self.tick*.024;g=self.rng
  self.lamp=.5+.5*np.sin(phase)
  gradient=np.linspace(.25,1,self.shape[0])[:,None]
  feed=.018*self.lamp*gradient*g.uniform(.7,1.3,self.shape)
  self.inflow+=feed.sum();self.field=diffuse(self.field,.065)+feed
  self.air=diffuse(self.air,.09)
  out=.008*(self.air-(19+2*np.sin(phase-.9)+gradient))
  self.air-=out;self.outflow+=out.sum()
  tile=self.tiles();diff=.035*(self.air[tile]-self.temp)
  np.add.at(self.air,tile,-diff);self.temp+=diff
  occ=np.bincount(np.ravel_multi_index(tile,self.shape),minlength=self.field.size).reshape(self.shape)
  take=np.minimum(.018*self.stock,self.field[tile]/np.maximum(1,occ[tile]))
  self.e+=take;np.add.at(self.field,tile,-take)
  self.force[:]=g.normal(0,.022,self.x.shape)
  self.force[:,self.domain%2]+=.08*np.sin(self.x[:,1-self.domain%2]*.7+phase)*(1+self.domain)
 def collide(self):
  i,j,r,d=self.pairs();b=r<self.diam;i,j,r,d=i[b],j[b],r[b],d[b]
  unit=d/np.maximum(r[:,None],1e-12);unit[r==0]=[1,0]
  inv=1/(1+self.stock);frac=inv[i]/(inv[i]+inv[j])
  closing=np.minimum(0,((self.v[j]-self.v[i])*unit).sum(1))
  for a,am in [(self.x,self.diam-r),(self.v,-1.35*closing)]:
   delta=unit*am[:,None]
   np.add.at(a,i,-frac[:,None]*delta);np.add.at(a,j,(1-frac[:,None])*delta)
  np.add.at(self.hp,i,.005*closing);np.add.at(self.hp,j,.005*closing)
  np.clip(self.hp,0,1,out=self.hp)
  exchange=.018*(self.temp[i]-self.temp[j]);np.add.at(self.temp,i,-exchange);np.add.at(self.temp,j,exchange)
  self.contacts=np.column_stack([i,j])
  hit=(self.x<.37)|(self.x>self.side-.37)
  self.v[hit]*=-.45;np.clip(self.x,.37,self.side-.37,out=self.x)
 def step(self,action,load):
  n=self.n;self.moves=[];self.nature()
  work=.004+.003*load+.035*(action**2).sum(1)
  cost=np.minimum(self.e[:n],work);self.lastCost=cost
  a=action*(cost/work)[:,None];self.e[:n]-=cost;self.temp[:n]+=cost
  self.force[:n]+=a[:,:2]*6;self.sound=a[:,4:6].copy()
  i,j,r,d=self.pairs();near=(i<n)&(r<1.22)
  i,j,r,d=i[near],j[near],r[near],d[near]
  u=d/np.maximum(r[:,None],1e-10);push=u*a[i,2,None]*2
  np.add.at(self.force,j,push);np.add.at(self.force,i,-push)
  touch=r<=self.diam+.045
  for ix in np.flatnonzero(touch):
   a0,b=int(i[ix]),int(j[ix])
   if a[a0,6]>.18:self.links.add((a0,b))
  for first,second in sorted(self.links):
   vec=self.x[second]-self.x[first]
   if a[first,6]<-.18 or vec@vec>2.25 or min(self.hp[first],self.hp[second])<.1:self.links.remove((first,second))
   else:self.force[first]+=vec*1.3;self.force[second]-=vec*1.3
  for p,q in [(i[touch],j[touch]),(j[touch],i[touch])]:
   allowed=p<n;p,q=p[allowed],q[allowed];amt=a[p,3]*.035
   self.transfer(np.where(amt>0,p,q),np.where(amt>0,q,p),abs(amt),'contact')
  self.v=np.clip(.90*self.v+self.dt*self.force/(1+self.stock[:,None]),-1.5,1.5)
  self.x+=self.v*self.dt;self.collide()
  repair=np.minimum(self.e,.003*(1-self.hp))
  self.hp+=repair;self.e-=repair;self.temp+=repair
  self.tick+=1
  if not np.isfinite(self.x).all() or self.e.min()<-1e-9 or np.max(abs(self.residual()))>1e-7:raise ArithmeticError('world ledger')
if __name__=='__main__':
 from base import dump,DATA
 w=World(16,701);w.x[1]=w.x[0]+[.43,0];w.v[1]=[-.45,0];a=np.zeros((16,7));a[0,3]=a[0,6]=1
 w.step(a,0);assert w.moves and w.links and w.hp.min()<1
 a[0,6]=-1;w.step(a,0);assert (0,1) not in w.links
 peak=0
 for i in range(400):
  w.step(a,0);peak=max(peak,abs(w.residual()).max())
 assert w.tick==402 and w.x.min()>=.37 and w.x.max()<=w.side-.37
 dump(DATA/'stage2.json',dict(peak=peak,ticks=w.tick,link=True,collision=True,mass=w.stock.sum(),inflow=w.inflow,outflow=w.outflow))
 print(peak)
