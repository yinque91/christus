from world import World, np
class Medium19(World):
 def step(self,action,load):
  n=self.n;self.moves=[];self.nature()
  work=.004+.003*load+.035*(action**2).sum(1)
  cost=np.minimum(self.e[:n],work);self.lastCost=cost
  a=action*(cost/work)[:,None];self.e[:n]-=cost;self.temp[:n]+=cost
  drive=a[:,:2].copy()
  if self.gate:
   drive[:,0]=(a[:,0]+self.gate*a[:,1])/np.sqrt(2.)
   drive[:,1]=0
  if self.bypass>=0:drive[self.bypass]=self.external
  self.lastDrive=drive
  self.force[:n]+=drive*6;self.sound=a[:,4:6].copy()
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
