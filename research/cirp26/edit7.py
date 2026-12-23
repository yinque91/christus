from pathlib import Path
p=Path('revision7/learner.py')
s=p.read_text('utf-8-sig').replace('self.loss=np.zeros(22)','self.loss=np.zeros(23)').replace('np.eye(22)','np.eye(23)').replace('self.reliability=np.zeros(22)','''self.edge=np.zeros((20,20,2));self.pair=(0,1)
  self.cells=np.zeros((5,20,20,4,3))''')
s=s.replace('  pred=np.concatenate([prior[:,None],linear[:,None],local],axis=1)','''  i,j=self.pair
  r=self.cells[np.arange(5),i,j,2*b[:,i]+b[:,j]]
  pairPred=r[:,:2]/(.5+r[:,2:])
  pred=np.concatenate([prior[:,None],linear[:,None],local,pairPred[:,None]],axis=1)''')
s=s.replace('  Q=self.cov[a]', '''  if self.mode not in ('noLong','fixed','linear'):
   # Incremental residual association, no channel names, no target feature supplied.
   code=bits*2-1
   self.edge=.93*self.edge+np.outer(code,code)[:,:,None]*err[1]
   w=np.sum(self.edge**2,axis=2);np.fill_diagonal(w,-1)
   link=tuple(map(int,np.unravel_index(w.argmax(),w.shape)))
   if link!=self.pair:self.links.append([self.t,self.pair,link,uid])
   self.pair=link
   self.cells[a,ii[:,None],ii[None,:],2*bits[:,None]+bits[None,:]]+=np.r_[y,1]
  Q=self.cov[a]''')
s=s.replace("if self.mode=='noLong':self.cov[a]=Q","if self.mode=='noLong':self.cov[a]=Q")
s=s.replace('  return {k:v for k,v in vars(self).items() if k not in (\'memory\',\'sources\')}','''  s={k:v for k,v in vars(self).items() if k not in ('memory','sources','cells')}
  # Full cell bank is recoverable from ordered action/feedback; retain active readout.
  i,j=self.pair;s['selectedCells']=self.cells[:,i,j];return s''')
s=s.replace(" return w[0]*p+w[1]*lin+np.einsum('bank,n->bak',sm,w[2:])",""" i,k=agent.pair
 r=agent.cells[np.arange(5)[None,:],i,k,2*hit[:,:,i]+hit[:,:,k]]
 return w[0]*p+w[1]*lin+np.einsum('bank,n->bak',sm,w[2:-1])+w[-1]*r[:,:,:2]/(.5+r[:,:,2:])""")
p.write_text(s,'utf8')

