"""Exploratory change-point readout. No scene properties or change schedule."""
import numpy as np
def split(bank):
 n=len(bank.ids)
 # Encode observed effects by action and top learned partition, allowing an unknown
 # temporal break. Fit from past observations only. MDL penalizes extra cells.
 loss=bank.loss.copy();loss[:,1:][:,~bank.active]=np.inf
 offset,k=np.unravel_index(loss.argmin(),loss.shape)
 context=(np.array(bank.x)[:,k-1]>bank.cut[k-1]).astype(int) if k else np.zeros(n,int)
 ids=context*5+np.array(bank.act)
 y=np.array(bank.y)-offset*np.array(bank.drift)
 assigned=np.eye(10)[ids]
 count=assigned.cumsum(0)
 sums=(assigned[:,:,None]*y[:,None,:]).cumsum(0)
 def code(m,s):
  fit=(s*s).sum(-1)/np.maximum(1,m)
  return (-fit+2*(m>0)*np.log(n)).sum(-1)
 no=float(code(count[-1],sums[-1]))
 cost=code(count,sums)+code(count[-1]-count,sums[-1]-sums)+2*np.log(n)
 loc=int(cost.argmin())
 return (loc+1 if cost[loc]<no else 0),int(offset),int(k),float(no-cost[loc])
def revised(bank,x,v,start):
 # Keep the concept catalogue and all old cases. Alter which dated cases supply means.
 import copy
 other=copy.copy(bank)
 for name in ['x','drift','ids','y','act']:setattr(other,name,getattr(bank,name)[start:])
 return other.infer(x,v)

