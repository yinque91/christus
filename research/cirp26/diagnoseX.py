from phaseX import *
from scoreX import group,cfg
def diag(n,baseline):
 d=readX(X,n);l,_=load9(n)
 blind=match(np.array([features(r['probes'][0])['bias'] for r in l['data']]),np.array([features(r)['bias'] for r in baseline['raw']]))
 assert blind['unique']==baseline['matches']['bias']['unique']
 counts=[]
 for i in range(3):
  with zipfile.ZipFile(out/f'{n}-{i}-108.zip') as f:b=json.loads(f.read('bank'))
  cut=b['cut'][2];ix=(np.array(b['x'])[:,2]>cut)*5+b['act']
  counts.append(np.bincount(ix,minlength=10).reshape(2,5))
 logs=d['log'];g=[];obs=[]
 for j,records in enumerate(zip(*logs)):
  acts=[z['a'] for z in records]
  for i,r in enumerate(records):
   c=counts[i][int(r['x'][2]>cut)];q=np.array(r['est'][0][2:7]);a=r['a']
   def vote(score):
    w=score[acts];return float(score[a]==max(w))/sum(w==max(w))
   g.append(dict(least=c[a]==min(c),scoreMatchesMin=np.array_equal(c==min(c),r['score']==np.max(r['score'])),predictMost=c[q.argmax()]==max(c),ownCount=np.mean((q-q.mean())*(c-c.mean())),countAttribution=vote(-c),priorAttribution=vote(q),reversePostHoc=vote(-q),prevRepeat=j>0 and a==logs[i][j-1]['a'],exactTie=list(r['score']).count(max(r['score']))>1))
   c[a]+=1
  # Balanced same-size pooled counterfactual fitted separately below
 m=Model()
 for j in range(108):feed(m,l['data'][j%3]['log'][j])
 for j,records in enumerate(zip(*logs)):
  for r in records:
   h=m.predict(np.array(r['x']),np.array(r['reg']),np.array(r['pred']))[0]
   obs.append((h[0]-r['target'][0])**2-(r['est'][0][0]-r['target'][0])**2)
  feed(m,records[j%3])
 return dict(old=blind['unique'],balancedMinusSelf=np.mean(obs),**{k:np.mean([r[k] for r in g]) for k in g[0]})
if __name__=='__main__':
 with gzip.open('blind9.gz') as f:past=json.load(f)
 rows=[diag(n,h) for n,h in zip(cfg['parents'],past,strict=True)]
 info=group(rows);put('DIAGNOSIS_X.json',dict(rows=rows,summary=info))
 print({k:v['mean'] for k,v in info.items()})


