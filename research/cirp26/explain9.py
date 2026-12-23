from evaluate9 import *
from formation import sight
def predict(bank,pair,keep):
 u=sight(pair[1]);v=u[:2]-sight(pair[0])[:2]
 hit=(np.array(bank['x'])[:,2]>bank['cut'][2])==(u[2]>bank['cut'][2])
 a=np.array(bank['act']);r=np.array(bank['y'])-np.array(bank['drift'])
 return np.stack([v+r[hit&(a==i)&keep].mean(0) for i in range(5)])
if __name__=='__main__':
 controls=[];big=0
 for n in read('protocol9.json')['seeds']:
  d,_=load9(n);cases=list(panel(n));rows=[]
  for i,z in enumerate(d['data']):
   for t in (36,108):
    with zipfile.ZipFile(out/f'{n}-{i}-{t}.zip') as f:bank=json.loads(f.read('bank'))
    j=np.arange(t+144);mask=(j<144)|(j>=180)
    pred=np.array([predict(bank,x,j>=0) for x,y in cases])
    expected=vec(z['probes'][0 if t==36 else -1],'pred')
    big=max(big,abs(pred-expected).max())
    if t==108:rows.append(np.array([predict(bank,x,mask) for x,y in cases]))
  y=np.array([y for x,y in cases])
  controls.append(dict(n=n,removedMSE=np.mean((rows-y)**2),removedDist=np.mean((rows-np.roll(rows,1,axis=0))**2)))
 info=dict(maxError=big,rows=controls,removedMSE=stats([v['removedMSE'] for v in controls]),removedDist=stats([v['removedDist'] for v in controls]))
 print(big,info['removedMSE'],info['removedDist']);put('formula9.json',info)

