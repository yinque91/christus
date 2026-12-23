from phaseX import *
U=X/'other';U.mkdir(exist_ok=True)
def prior96():
 m=Model()
 for n in read('PROTOCOL_X.json')['parents']:
  d,_=load9(n)
  for v in d['data']:
   for r in v['log']:feed(m,r)
 return m
def public(v):
 # peers only see a shared observable state, proposed forecast, action and subsequently feedback
 return np.array(v['x'][:10]),np.zeros(24),np.array(v['pred'])
def pick(prob,actions):
 q=prob[actions];return (q==max(q))/sum(q==max(q))
def multi(n,s,globalM):
 data=readX(X,n);logs=data['log'];g=np.random.default_rng([s,219])
 peers=[Model() for _ in range(3)];events=[]
 for t,rs in enumerate(zip(*logs)):
  order=g.permutation(3)
  actions=np.array([rs[j]['a'] for j in order])
  # labels and original positions are used only to score the permutation
  pre=[m.predict(*public(r)) for m,r in zip(peers,rs)]
  for i,r in enumerate(rs):
   prediction=np.array(r['est'][0][2:7])
   cred=pick(prediction,actions)
   other=(i+1)%3
   x=np.array(r['x']);reg=np.array(r['reg']);p=np.array(r['pred'])
   globalF=globalM.predict(x,reg,p)[0]
   # Forecast accuracy using others' different histories versus their personal observations
   events.append(dict(t=t,order=order,actions=actions,credit=cred,correct=cred[np.where(order==i)[0][0]],otherAct=pre[other][0][2:7],otherTruth=rs[other]['a'],otherForecast=rs[other]['pred'],otherActual=rs[other]['y'],ownForecast=p,globalF=globalF,peerRisk=pre[other][0][0],ownRisk=pre[i][0][0],ownCorrect=r['target'][0],peerCorrect=rs[other]['target'][0],proposalMismatch=r['a']!=rs[other]['a'],clone=pick(prediction,np.full(3,r['a']))))
  for j,r in enumerate(rs):peers[j].update(pre[j],r['a'],np.array(r['y']),np.array(r['pred']),r['gain'])
 return dict(events=events,models=[vars(v) for v in peers])
if __name__=='__main__':
 if 'freeze' in sys.argv:
  put('socialX.json',dict(code=sha(root/'socialX.py'),method='Shuffled observed triplets. Own pre-outcome action forecast evaluated on observed actions by fractional argmax. Online public observer updates after prediction. Auxiliary 96 historical pool fixed. No social policy.'))
 else:
  assert sha(root/'socialX.py')==read('socialX.json')['code']
  cfg=read('PROTOCOL_X.json');m=prior96()
  for n,s in zip(cfg['parents'],cfg['seeds']):
   control()
   if (U/f'{n}.json').exists():readX(U,n);continue
   writeX(U,n,multi(n,s,m),[])

