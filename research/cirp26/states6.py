from base6 import *
from world2 import Bench,draw
from formation import sight
from state5 import state
def forkreg(p,mode,swap,n):
 q=copy.deepcopy(p);b=q.b;reg=b.reg;g=np.random.default_rng([n,995])
 if mode=='swap':
  b.reg=copy.deepcopy(swap.b.reg);b.net.z[R]=swap.b.net.z[R].copy()
 if mode in ('zero','perm'):
  for a in [reg.fast,reg.mid,reg.long,reg.innovation,reg.pending,b.net.z[R]]:
   if mode=='zero':a.fill(0)
   else:g.shuffle(a)
 if mode=='unlearned':reg.transition.fill(0)
 return q
def brief(q,o):
 b,x,v,options,h,w,s=o
 top=np.argsort(h['weight'].ravel())[-6:]
 return dict(state=b.reg.project(),attention=b.attention,retrieved=int(b.retrieved),candidates=options,pred=h['pred'],score=h['score'],a=w,support=s,methods=top,comm=b.net.z.copy(),loss=q.bank.loss.copy())
def state_trials(n,parent):
 p=parent[0];forks=[]
 for k in [2,0]:
  q=copy.deepcopy(p)
  for j in range(20):
   b=Bench(pairid(n),k if j<8 else 0,n*300+j)
   o=q.observe(b.sample());a=o[5];q.accept(o,a,b.apply(a),f'stim/{k}/{j}')
  forks.append(q)
 full,other=forks;out={};ref=[]
 for mode in ['full','zero','restore','swap','perm','history','unlearned']:
  q=forkreg(full if mode!='history' else other,mode,other,n)
  first=copy.deepcopy(q.b.reg);logs=[]
  for j in range(24):
   b=Bench(pairid(n),0,n*300+100+j)
   pair=b.sample();o=q.observe(pair);rec=brief(q,o)
   if mode=='full':ref.append(o[5])
   a=ref[j];f=b.apply(a);actual=sight(f)[:2]-o[1][:2]
   rec.update(executed=a,actual=actual,error=np.mean((actual-o[4]['pred'][a])**2),world_error=np.mean((o[0].predict(o[3][a])[0]-tiles(f/255.))**2))
   q.accept(o,a,f,f'common/{j}')
   rec['after']=q.b.reg.project()
   # action preferences tested on an independent clone of the same external trial
   if j in (0,11,23):
    u=copy.deepcopy(q);h=u.observe(pair);u.accept(h,h[5],b.apply(h[5]),'free');rec['free']=[h[5],u.bank.y[-1]]
   logs.append(rec)
  out[mode]=dict(rows=logs,initial=vars(first),final=vars(q.b.reg))
 assert encode(out['full'])==encode(out['restore'])
 return out
def preferences(n,parent):
 p=parent[0]
 def mirrors():
  left,right=copy.deepcopy(p),copy.deepcopy(p)
  right.bank.act=[7-a if a in (3,4) else a for a in right.bank.act]
  return [left,right]
 def cards(pic,loc=0,icon=0):
  # Invariant key code by intensity, equally sized movable glyphs.
  im=pic.copy()
  for t in range(2):
   x=16+64*(t^loc)
   im[...,3:8,x-2:x+3]=168+36*t
   im[...,4:7,x+(-1 if t^icon else 1)]=im[...,0,0][...,None]
  return im
 def probe(qs,j,loc=0,icon=0):
  b=Bench(pairid(n),0,n*500+200+j);pair=cards(b.sample(),loc,icon)
  score=np.mean([q.observe(pair,True)[4]['score'][3:5] for q in qs],axis=0)
  raw=score.copy()
  tie=abs(score[0]-score[1])<1e-10
  # yoked antithetic tie randomisation, independent of feedback
  g=np.random.default_rng([n,j//2,544])
  pick=(int(g.integers(2))+j%2)%2 if tie else int(np.argmax(score))
  return dict(raw=raw,score=score,tie=bool(tie),key=pick+3,side=pick^loc,icon=pick^icon)
 def batch(qs,loc=0,icon=0):return [probe(qs,j,loc,icon) for j in range(8)]
 prior=batch(mirrors())


 assert all(a['tie'] for a in prior) and sum(a['key']==3 for a in prior)==4
 if '--sym' in sys.argv:return prior
 out={}
 for index in (3,4):
  qs=mirrors();events=[]
  def train(stage,count,reverse=False,neutral=False):
   for t in range(count):
    j=len(events);a=(t%3) if neutral else 3+(t+n)%2
    b=Bench(pairid(n),0,n*500+j);pair=b.sample()
    outcome=b.apply(a if neutral or (a==index)!=reverse else 0)
    pair=cards(pair);outcome=cards(outcome)
    rec=[]
    for q in qs:
     o=q.observe(pair);pred=o[4]['pred'][a]
     y,_,_=q.accept(o,a,outcome,f'pref/{index}/{stage}/{j}')
     rec.append([pred,y,q.b.reg.project(),q.b.effort])
    events.append([j,a,rec])
  train(0,16)
  r=dict(learn=batch(qs),position=batch(qs,1),icon=batch(qs,0,1),zero=batch([forkreg(q,'zero',p,n) for q in qs]))
  train(1,64,neutral=True);r['delay']=batch(qs)
  train(2,32,reverse=True);r['reverse']=batch(qs)
  r['events']=events;out[str(index)]=r
 return dict(prior=prior,groups=out)

