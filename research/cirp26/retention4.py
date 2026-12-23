from channels4 import *
from verify11 import load as hydrate
from methods4 import length
from analysis4 import forest
def rms(s,x,motor,actual):
 u=s.view(x)[-1][np.arange(len(x)),motor]
 target=actual-x[:,8:10]*s.offset
 return float(np.mean(np.sum((u-target)**2,axis=1))**.5)
def history_metrics(b,s,x,motor,actual,old):
 return dict(rms=rms(s,x,motor,actual),screen=mean(oldscore(b,old)))
def rebuild(z,path,base,initial):
 b,c=hydrate(z,path,'',*base)
 record=loadz(z,path+'.state');s=copy.deepcopy(initial)
 for name,v in record['search'].items():
  if isinstance(getattr(s,name,None),np.ndarray):v=np.array(v)
  setattr(s,name,v)
 return b,s
def retention(n,base):
 p,s=parent4(n,base)
 motor=np.array(p.bank.act);x=np.array(p.bank.x)[:,:10];y=np.array(p.bank.y)
 rows=dict(start=history_metrics(p.b,s,x,motor,y,base[2]))
 with source4(n) as z:
  for arm in 'ABCDEFGHI':
   b,q=rebuild(z,'arms/'+arm+('/cycle24' if arm=='A' else '/end'),base,s)
   rows[arm]=history_metrics(b,q,x,motor,y,base[2])
  hist=loadz(z,'arms/A/discovery')
  # Predictive test on *all* outcomes, unseen to learner except its chosen two.
  with np.load(BytesIO(z.read('novel/raw.npz'))) as f:post=f['outcomes']
  test=loadz(z,'arms/A/test')
  xall=np.array([e['inputs'] for e in test])
  full=np.concatenate([[sight(y)[:2] for y in q] for q in post]).reshape(*xall.shape[:2],2)
  full=full-xall[:,:,2]-[48.,30.]
  from methods4 import outputs,err
  phases=[]
  for bank in [hist[0]['incumbent']]+[h['retained'] for h in hist]:
   bank=forest(bank);yh=outputs(bank,xall.reshape(-1,10,2)).reshape(len(test),11,len(bank),2)
   # Condition on one passive trace only, evaluate all ten possible follow-ups.
   prior=(1+np.sum((yh[:,0]-full[:,0,None,:])**2,axis=-1)/2)**-2;prior/=prior.sum(1,keepdims=True)
   estimate=np.einsum('ns,nhsv->nhv',prior,yh)
   loss=np.sum((estimate[:,1:]-full[:,1:])**2,axis=2)
   phases.append(dict(test=float(loss.mean()**.5),bank=bank))
 return dict(seed=n,scores=rows,cycles=phases)
def main():
 verify4();ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x40)
 base=parents();deadline=time.time()+1400;rows=[]
 for n in read4(ROOT/'protocol4.json')['seeds']:
  while not (DEST/'formal4'/f'{n}.json').exists():
   if time.time()>deadline:raise TimeoutError()
   gate4(DEST/'formal4');time.sleep(3)
  rows.append(retention(n,base))
 report=dict(old={a:{k:mean(r['scores'][a][k] for r in rows) for k in ['rms','screen']} for a in rows[0]['scores']},
  cycles=[mean(r['cycles'][i]['test'] for r in rows) for i in range(4)])
 print(report);write4(DEST/'retention4.json',dict(summary=report,rows=rows))
if __name__=='__main__':main()

