from evaluate9 import *
from itertools import permutations
def match(x,y):
 def center(v):return v-v.mean(axis=0)
 x,y=center(x),center(y)
 costs=np.array([np.mean((x-y[list(p)])**2) for p in permutations(range(3))])
 indices=np.flatnonzero(costs<=min(costs)+1e-12)
 return dict(costs=costs,n=len(indices),credit=float(0 in indices)/len(indices),unique=int(len(indices)==1 and 0 in indices))
def features(rows):
 y=np.array([v['y'] for v in rows])
 a=np.eye(5)[[v['a'] for v in rows]]
 p=np.array([v['pred'] for v in rows])
 return dict(bias=(p-y).mean(0),actions=a.mean(0),mean=p.mean(0),reg=np.mean([v['reg'] for v in rows],0))
def blind(n,parent):
 d,_=load9(n);early=[];late=[];raw=[]
 cases=[]
 for j in range(12):
  w,pair=scene(n,500+j,None,2+j%2)
  cases.append((pair,np.array([sight(w.apply(a))[:2]-sight(pair[1])[:2] for a in range(5)])))
 for i,z in enumerate(d['data']):
  q=reload9((out/f'{n}-{i}-108.zip').read_bytes(),parent)
  raw.append(probe9(q,cases))
  early.append(features(z['probes'][0]));late.append(features(raw[-1]))
 return dict(n=n,raw=raw,matches={k:match(vec(early,k),vec(late,k)) for k in early[0]})
if __name__=='__main__':
 h=sha(root/'blind9.py')
 if 'freeze' in sys.argv:
  put('blind_protocol9.json',dict(code=h,parent=sha(root/'protocol9.json'),status='post hoc held domains 2,3. 32 triplets. All six permutations scored by centered MSE. Primary unique correct assignment of all three branches by action-specific mean signed residual. Uniform chance 1/6, ties do not count. Secondary action frequency, raw forecast and regulatory vector. No new fitting.'));sys.exit()
 assert read('blind_protocol9.json')['code']==h
 p=origin();rows=[]
 for n in read('protocol9.json')['seeds']:
  check();rows.append(blind(n,p))
 with gzip.open('blind9.gz','xb') as f:f.write(encode(rows))
 report={}
 for k in rows[0]['matches']:
  w=sum(r['matches'][k]['unique'] for r in rows)
  report[k]=dict(unique=w,tied=sum(r['matches'][k]['n']>1 for r in rows),p=sum(comb(32,j)*5**(32-j) for j in range(w,33))/6**32)
 put('blind9.json',report);print(report)

