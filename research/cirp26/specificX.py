"""Secondary: does a learned combination use the accuracy forecast alone?"""
from causalX import *
def fit(log):
 # Fit two free coefficients to observed residuals only. No sign constraint on either coefficient.
 A=np.eye(2);b=np.zeros(2)
 for r in log:
  a=r['a'];x=np.outer(r['res'][a],[1,r['est'][0][0]])
  A+=x.T@x;b+=x.T@(np.array(r['y'])-r['pred'][a])
 return np.linalg.solve(A,b)
def compute(n):
 d=readX(X,n);f=readX(Y,n);rows=[]
 for i,v in enumerate(f['log']):
  w=fit(d['log'][i]);group=[];history=np.mean([r['est'][0][0] for r in d['log'][i]])
  m=recover(d['snap'][-1][i][0],0)
  for j,r in enumerate(v['arms']['removed']['rows']):
   args=[np.array(r[k]) for k in ('x','reg','base')]
   u,h,_,_=m.predict(*args)
   z=recover(d['snap'][-1][(i+1)%3][0],0).predict(*args)[0]
   alt={}
   for name,t in dict(full=u[0],swap=z[0],mean=history,restore=u[0],zero=0.).items():
    c=float(np.clip(w@[1,t],0,1));pred=args[2]+c*h
    score=np.array(r['baseScore'])+c*(1-c)*np.sum(h*h,1)
    a=int(np.lexsort((r['support'],score))[-1])
    alt[name]=dict(t=t,c=c,a=a,p=pred,mse=np.mean((pred-r['y'])**2),chosen=np.mean((pred[a]-r['y'][a])**2))
   assert encode(alt['full'])==encode(alt['restore'])
   group.append(alt)
  rows.append(dict(w=w,group=group))
 return rows
if __name__=='__main__':
 if 'freeze' in sys.argv:
  put('specific_protocolX.json',dict(code=sha(root/'specificX.py'),status='Exploratory only. Fixed original 12-step trajectory observations, learn convex combination by ridge on 184 past outcomes, vary scalar alone. No intervention fed back to original or extension.'))
 else:
  assert read('specific_protocolX.json')['code']==sha(root/'specificX.py')
  report=[];allrows=[]
  for n in read('PROTOCOL_X.json')['parents']:
   control();z=compute(n);allrows.append(z);u=sum([r['group'] for r in z],[])
   report.append({k:dict(choices=sum(r[k]['a']!=r['full']['a'] for r in u),error=np.mean([r[k]['mse']-r['full']['mse'] for r in u]),chosen=np.mean([r[k]['chosen']-r['full']['chosen'] for r in u])) for k in u[0]})
  with gzip.open('specificX.gz','xb') as fh:fh.write(encode(allrows))
  put('SPECIFIC_X.json',dict(rows=report,summary={k:{a:stats([row[k][a] for row in report]) for a in report[0][k]} for k in report[0]}))

