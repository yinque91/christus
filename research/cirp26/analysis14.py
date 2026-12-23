from formal14 import *
from hidden14 import exam,score
from evaluate9 import stats
from itertools import groupby
from scoreXI import reduce11
def summ(a,m=1):
 x=np.array(a,dtype=float);sd=x.std(ddof=1)
 return dict(**stats(x,m),sd=sd,dz=x.mean()/sd if sd>1e-14 else None)
def window(t,events,loss,transfer,harm,old):
 e=events[:t];active=[x[0] for x in e]
 down=loss[1:t+1]>loss[0]+1e-12
 return dict(loss=loss[t],testGain=loss[0]-loss[t],transfer=transfer[t],harm=harm[t],oldRisk=old[t],worstRun=max([len(list(g)) for b,g in groupby(down) if b]+[0]),decline=int(down[-1]),practice=sum(x[5]!=None for x in e),updates=e[-1][-1],**{k:active.count(k) for k in labels})
def detail(d,z,ref,rows,windows):
 q,m,r,u,l,H,A=d;events=z['events'];W=np.array([r.W]+z['W'])
 loss,transfer,harm=score(rows,W)
 f=np.einsum('ab,tbc->tac',u,W);methods=f.argmin(2);old=l[np.arange(len(l)),methods].mean(1)
 gaps=np.sort(f,axis=2);gap=gaps[:,:,1]-gaps[:,:,0]
 result={str(t):window(t,events,loss,transfer,harm,old) for t in windows}
 counts=Counter();seen=set();last=None;facts=[];brier=[];pred=[];measured=[];by=Counter();review=[];chain=[]
 for t,e in enumerate(events):
  op,j,Q,nextQ,item,ob,learn,est,F,raw,proposal,change,updates=e
  typ=None;delta=harm[t]-harm[t+1]
  if item or ob:
   if item:
    src=int(q.sources[j]);best=int(l[j].argmin());repeat=item[0]>0
   else:
    src=ob[0];best=int(np.argmin(ob[4]));repeat=False
   if repeat:typ='repeat'
   elif src in seen:typ='same'
   elif last is None:typ='first'
   elif last==best:typ='agree'
   else:typ='conflict'
   seen.add(src);last=best;by[typ]+=1
   facts.append([t,typ,src,best,float(delta),float(est[0]),float(gap[t+1,j]-gap[t,j]) if item else None,op])
  if ob:
   connected=bool(Q and Q['active']);counts['linked']+=int(connected)
   if connected:
    a,b=pairs[Q['pair']];disc=np.linalg.norm(np.subtract(ob[2][a],ob[2][b]))
    chain.append([t,Q['id'],j,disc,ob[4][a]-ob[4][b],loss[t]-loss[t+1]])
   counts['evidence']+=len(learn)
  if ob or op=='REEVALUATE':
   y=.5 if abs(delta)<=1e-12 else float(delta>0);p=float(np.clip(.5+est[1],0,1))
   brier.append((p-y)**2);pred.append(est[0]);measured.append(delta)
   review.append([t,p,y,est[0],delta,loss[t]-loss[t+1],typ])
  counts['different']+=int(e[:2]!=ref[t][:2])
  counts['requestDiff']+=int((j if ob else None)!=(ref[t][1] if ref[t][5] else None))
  counts['newQ']+=int(bool(nextQ and (not Q or Q['id']!=nextQ['id'])))
 result['final']=dict(brier=np.mean(brier) if brier else .25,coverage=len(brier),prediction=np.mean(pred) if pred else 0.,actual=np.mean(measured) if measured else 0.,change=int(sum(methods[0]!=methods[-1])),**{k:counts[k] for k in ('linked','evidence','different','requestDiff','newQ')},**{k:by[k] for k in ('first','repeat','same','agree','conflict')})
 return result,dict(loss=loss,mirror=transfer,mse=harm,old=old,sources=facts,expected=review,bridge=chain)
def contrasts(a):
 f=a['full']['60']
 return [a['noSource']['60']['loss']-f['loss'],.25-a['full']['final']['brier'],a['noWrite']['60']['loss']-f['loss'],a['noLink']['60']['loss']-f['loss'],a['noEval']['60']['loss']-f['loss'],a['original']['60']['transfer']-f['transfer']]
def main():
 h=lock14();cfg=cfg14();seal=read('SEALED_XIV.json');out=[];groups=[];effects=[]
 target=root/'evaluation14';target.mkdir(exist_ok=True)
 for n,s in zip(cfg['parents'],cfg['seeds']):
  guard14();verifyIndex(n);assert seal['hashes'][str(n)]==sha(base14/f'{n}.json')
  pop=parents14(n);g=[]
  for i,d in enumerate(pop):
   path=target/f'{n}-{i}.gz'
   if path.exists():entry=getgz(path)['summary']
   else:
    rows=exam(d,s);r=getgz(base14/f'{n}-{i}.gz');a={};extra={}
    for k in cfg['arms']:a[k],extra[k]=detail(d,r[k],r['full']['events'],rows,cfg['windows'])
    entry=dict(n=n,s=s,i=i,arms=a);putgz(path,dict(summary=entry,measures=extra,test=rows))
   out.append(entry);g.append(entry['arms'])
  group=reduce11(g,np.mean);groups.append(group);effects.append(contrasts(group));print(n,flush=True)
 assert not blocked
 put('RESULTS_XIV.json',dict(groups=groups,delta=effects,primary=[summ(x,6) for x in zip(*effects)],estimates=reduce11(groups,summ)))
if __name__=='__main__':main()
