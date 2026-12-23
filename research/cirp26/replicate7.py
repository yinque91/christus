"""Independent diagnostic on fresh previews. No new control contributes to policy state."""
from boundary7 import *
def confirm(n):
 m=old(n);g=np.random.default_rng([n,121]);q=Rival(m);last=0
 # all stimuli from one common generator. prior-to-action rejection sampling by evaluator
 x,_,y,z=render(n,'C',652,455);z=np.array(z)
 bad=z[:,0]!=z[:,1];sets=[np.where(~bad)[0],np.where(bad)[0]]
 for a in sets:g.shuffle(a)
 take=[0,0];rows=[];candidate=None
 for i in range(48):
  idx=[]
  for j in range(5):
   flag=int(i>=16 and g.random()<.125)
   idx.append(sets[flag][take[flag]]);take[flag]+=1
  ids=np.array(idx);h=np.column_stack([x[ids],np.eye(5),np.tile(np.eye(5)[last],(5,1))])
  prior=m.predict(h);d=q.candidates(prior,h);tie=g.random(5)
  scores={'full':d['score'],'count':-q.visits.copy(),'uniformModels':np.var(d['pred'],axis=1).sum(1)/(1+q.visits),'noEvidence':np.sum(prior**2,axis=1)/(1+q.visits),'shuffledReliability':np.sum(np.var(d['pred'],axis=1),axis=1)}
  w=np.roll(d['w'],1);pr=d['pred'];mean=np.einsum('aij,i->aj',pr,w)
  scores['shuffledReliability']=np.sum(np.sum((pr-mean[:,None])**2,axis=2)*w,axis=1)/(1+q.visits)
  chosen={k:int(np.lexsort((tie,v))[-1]) for k,v in scores.items()}
  a=chosen['full'];actual=y[ids[a],a]
  pre=bool(i>=16 and max(r['error'] for r in rows[-3:])<4 and d['w'][0]>.75)
  if pre and candidate is None:candidate=dict(step=i,bank=q.cells.copy(),state=copy.deepcopy(q.snapshot()))
  rows.append(dict(ids=ids,x=h,outcome=actual,flags=bad[ids]&(np.arange(5)>0),pre=pre,d=d,scores=scores,chosen=chosen,tie=tie,error=loss(d['result'][a],actual)))
  q.feedback(d,a,actual,str(i));last=a
 return dict(rows=rows,candidate=candidate)
def ag(d):
 allrows=d['rows'][16:];rows=[r for r in allrows if r['pre']]
 f=lambda h:{k:sum(int(r['flags'][r['chosen'][k]]) for r in h) for k in allrows[0]['chosen']}
 return dict(total=len(rows),selected=f(rows),window=f(allrows),null=sum(sum(r['flags'][1:])/4 for r in rows))
if __name__=='__main__':
 file='replicate_protocol7.json'
 if 'freeze' in sys.argv:
  freeze7(file,['replicate7.py','boundary7.py','revision7/learner.py','revision7/scenes.py'],dict(seeds=list(range(144000,144032)),test='independent within-parent new scenes. Same precondition. All stimuli from same generator. Positive if pre hits exceed matched random nonzero baseline AND unweighted model variance paired counterfactual, exact sign p<.025 each at seed level across 32. No adaptive tuning. Descriptive only.'))
 else:
  cfg=verify7(file);runset('confirm',cfg['seeds'],confirm,file)
  u=[ag(fetch('confirm',n)) for n in cfg['seeds']]
  v=dict(summary=stat(u),rows=u,lift=sign([q['selected']['full']-q['null'] for q in u]),uniform=sign([q['selected']['full']-q['selected']['uniformModels'] for q in u]))
  put('CONFIRM_VII.json',v);print(v['lift'],v['uniform'])

