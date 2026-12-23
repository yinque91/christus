"""L1: egocentric angular bins, thermal and somatic transducers. No ID channels."""
from base import np
class Bodies:
 def __init__(self,n):
  self.delay=np.zeros((n,52));self.last=np.zeros((n,7));self.n=n
  self.local=np.zeros(n,dtype=int)
 def sense(self,w,audio=True,mirror=False):
  n=self.n;i,j,r,d=w.pairs()
  a=np.r_[i,j];b=np.r_[j,i];r=np.tile(r,2);d=np.vstack([d,-d])
  bits=a<n;a,b,r,d=a[bits],b[bits],r[bits],d[bits]
  ray=(np.floor(np.arctan2(d[:,1],d[:,0])*4/np.pi).astype(int)%8)
  key=a*8+ray;order=np.lexsort((r,key))
  nearest=order[np.unique(key[order],return_index=True)[1]]
  x=np.zeros((n,8,5))
  aa=a[nearest];bb=b[nearest]
  x[aa,ray[nearest]]=np.column_stack((1-r[nearest]/3,np.tanh(w.v[bb]-w.v[aa]),np.tanh(w.stock[bb]/3),np.tanh((w.temp[bb]-20)/4)))
  # Boundaries reflect the body's motion if the optical attachment is installed.
  if mirror:
   close=w.x[:n,0]<1.5
   x[close,4]=np.column_stack((1-w.x[:n,0][close]/1.5,-w.v[:n,0][close],w.v[:n,1][close],np.tanh(w.stock[:n][close]/3),np.tanh((w.temp[:n][close]-20)/4)))
  y=np.zeros((n,2));s=b<n
  if audio:np.add.at(y,a[s],w.sound[b[s]]*(1-r[s,None]/3))
  contact=np.bincount(w.contacts.ravel(),minlength=w.m)[:n]
  layer=np.column_stack((w.v[:n],np.tanh(w.e[:n]/8),np.tanh(w.stock[:n]/2),np.tanh((w.temp[:n]-20)/4),w.hp[:n],np.tanh(contact),w.lamp+np.zeros(n),np.tanh(w.field[w.tiles()][:n]),w.lastCost))
  return np.column_stack((x.reshape(n,-1),np.tanh(y),layer))
 def observe(self,w,**kwargs):
  raw=self.sense(w,**kwargs);old=self.delay;self.delay=raw;self.local+=1
  return old
 def motor(self,w,voltage,regulated=True):
  gain=w.hp[:self.n]*np.tanh(w.e[:self.n])*np.exp(-((w.temp[:self.n]-20)/12)**2)
  self.last=np.tanh(voltage)*(gain[:,None] if regulated else 1.)
  return self.last
if __name__=='__main__':
 from world import World
 from base import dump,DATA
 b=Bodies(2);w=World(2,900);w.x[:]=7;w.x[:3]=[[1,1],[2,1],[3,1]];w.sound[1]=[.4,.2]
 assert not b.observe(w).any()
 z=b.observe(w);assert z.shape==(2,52) and abs(z[0,0]-2/3)<1e-12 and z[0,40]>0
 w.x[2]=[5,1];assert np.array_equal(z[0],b.sense(w)[0])
 w.air[0,0]+=w.e[1];w.e[1]=0;act=b.motor(w,np.ones((2,7)));assert not act[1].any()
 w.step(act,1);assert w.lastCost[0]>0
 dump(DATA/'stage3.json',dict(delay=1,occlusion=True,range=True,energy=True))

