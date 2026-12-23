"""Locked secondary transfer: no proposal or learning. New actuator and external responses."""
from transfer4 import *
from world2 import draw
from collections import Counter
def novel_world(n,k,j,role):
 # Unseen dynamics: partial impulse and shared acceleration during the response.
 pr,out,truth=build(n,k,0,j,role,93652)
 frames,_,commands,phase=pr
 speed=np.random.default_rng([n,ord(k),j,349])
 background=speed.integers(-1,2,2)
 new=[]
 for l,(pair,vec) in enumerate(zip(frames,truth)):
  p=np.rint(sight(pair[1])[:2])
  impulse=vec[:2] if role else vec[2:4]
  end=p+vec[4:6]+background+np.rint(impulse*(.6+.2*phase[l]))
  new.append(draw(end,2,5,180,15))
 return pr,np.array(new)
def job():
 d=DEST/'challenge4';d.mkdir(exist_ok=True)
 if not (d/'plan.json').exists():write4(d/'plan.json',dict(time=time.time(),sha=sha4(Path(__file__)),previous=sha4(DEST/'transfer4/summary.json'),scope='Secondary frozen third draw, damped impulse with shared unobserved acceleration. Compare pre-existing retained trees, expanded method, matched random proposals and no-assembly. No fitting or updating. AB Brier, C confidence. Separately remove numerical state in the seven prior positive cases.'))
 assert read4(d/'plan.json')['sha']==sha4(Path(__file__));verify4()
 ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x40)
 base=parents();rows=[]
 for seed in read4(ROOT/'protocol4.json')['seeds']:
  gate4(d);models=read4(DEST/'transfer4'/f'{seed}.json')['bank'];done=d/f'{seed}.json'
  if not done.exists():
   path=d/f'{seed}-{time.time_ns()}.zip'
   records=[]
   with source4(seed) as z,zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as log:
    prior=parent4(seed,base);b,s=rebuild(z,'arms/A/cycle24',base,prior[1])
    for k in 'ABC':
     for j in range(6):
      for role in (0,1):
       pr,post=novel_world(seed,k,j,role)
       x=senses(pr,s,b)[0];y=np.array([sight(q)[:2]-sight(p[1])[:2] for q,p in zip(post,pr[0])])
       neutral=x.copy();neutral[:,6:]=0
       predictions={}
       for name in ('online_old','online_compose','online_random','neutral_state','leaves'):
        bank=list(range(10)) if name=='leaves' else forest(models[name if name!='neutral_state' else 'online_old'])
        predictions[name]=evalbank(bank,neutral if name=='neutral_state' else x,y)
       records.append(dict(kind=k,j=j,role=role,scores={k:v[-1][0] for k,v in predictions.items()}))
       array(log,str(len(records)),frames=pr[0],cue=pr[1],cmd=pr[2],clock=pr[3],post=post,x=x,y=y)
       store(log,'record'+str(len(records)),predictions)
   write4(done,dict(file=path.name,sha=sha4(path),observed=records))
  obj=read4(done);assert sha4(d/obj['file'])==obj['sha']
  r={k:mean((u['scores'][k]-u['role'])**2 for u in obj['observed'] if u['kind']!='C') for k in obj['observed'][0]['scores']}
  c={k:mean(abs(u['scores'][k]-.5) for u in obj['observed'] if u['kind']=='C') for k in r}
  rows.append(dict(seed=seed,AB=r,C=c))
 report={k:{name:mean(q[k][name] for q in rows) for name in rows[0][k]} for k in ('AB','C')}
 report['wins_prior']=sum(q['AB']['online_compose']<q['AB']['online_old'] for q in rows)
 assert not blocked
 print(report);write4(d/'summary.json',dict(report=report,seedwise=rows))
if __name__=='__main__':job()

