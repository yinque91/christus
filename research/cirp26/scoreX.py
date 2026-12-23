from phaseX import *
from math import comb
cfg=read('PROTOCOL_X.json')
def avg(rows):
 if isinstance(rows[0],dict):return {k:avg([v[k] for v in rows]) for k in rows[0]}
 return np.mean(rows)
def group(rows):
 if isinstance(rows[0],dict):return {k:group([v[k] for v in rows]) for k in rows[0]}
 return stats(rows)
def sq(a,b):return np.mean((np.array(a)-b)**2)
def evaluate(n):
 d=readX(X,n);logs=d['log'];x={};primary={}
 l=readX(X/'stats',n)['scores']
 x['INDIVIDUATION']=dict(native={j:{k:v['unique'] for k,v in m.items()} for j,m in d['times'].items()},sufficient={j:dict(hit=v['match']['unique'],dist=v['dist'],mse=v['mse']) for j,v in l.items()})
 primary['blind256']=d['times']['256']['bias']['unique']
 r=sum(logs,[]);est=vec(r,'est');y=vec(r,'target')
 a={}
 for k,f in zip('ABCDEFGH',est.transpose(1,0,2)):
  e=(f-y)**2
  a[k]=dict(correct=e[:,0].mean(),error=e[:,1].mean(),action=e[:,2:7].mean(),gain=e[:,7].reshape(3,-1)[:,1:].mean(),help=e[:,8].reshape(3,-1)[:,1:].mean(),actHit=np.mean(np.argmax(f[:,2:7],1)==vec(r,'a')),early=e[:,0].reshape(3,-1)[:,:23].mean(),late=e[:,0].reshape(3,-1)[:,-23:].mean())
 for key,k in zip(('env','pool','peer'),'BCD'):primary[key]=a[k]['correct']-a['A']['correct']
 u=readX(X/'other',n)['events']
 x['SELF_PREDICTION']=dict(arms=a,global96=np.mean([(v['globalF'][0]-v['ownCorrect'])**2 for v in u]))
 primary['social']=vec(u,'correct').mean()-1/3
 x['SELF_OTHER']=dict(attribution=primary['social']+1/3,clone=np.mean([v['clone'][0] for v in u]),peerHit=np.mean([np.argmax(v['otherAct'])==v['otherTruth'] for v in u]),peerAcc=np.mean([(v['peerRisk']-v['peerCorrect'])**2 for v in u]),peerForOwn=np.mean([(v['peerRisk']-v['ownCorrect'])**2 for v in u]),mismatch=vec(u,'proposalMismatch').mean(),forecast=sq(vec(u,'otherForecast'),vec(u,'ownForecast')))
 chal=readX(X/'challenge',n)['trials']
 b={}
 for j,v in enumerate(chal[0]):
  b[v['k']]=avg([dict(error=q[j]['err'],confidence=q[j]['est'][0],brier=(q[j]['est'][0]-int(q[j]['err']<=1))**2,highWrong=int(q[j]['est'][0]>.8 and q[j]['err']>1),action=q[j]['a']!=q[0]['a'],shift=sq(q[j]['p'],q[0]['p']),attention=sq(q[j]['att'],q[0]['att']),retrieval=q[j]['rec']!=q[0]['rec']) for q in chal])
 x['BIAS_AWARENESS']=dict(challenges=b,blocks={str(j):avg([dict(error=v['error'],highWrong=int(v['est'][0][0]>.8 and v['error']>1),correct=v['target'][0],conf=v['est'][0][0]) for log in logs for v in log[j*23:j*23+23]]) for j in range(8)})
 fork=readX(X/'fork',n)['log']
 matched=sum([v['matched'] for v in fork],[])
 x['SELF_MODEL_ABLATION']={k:avg([dict(shift=sq(u['v'][k]['p'],u['v']['full']['p']),changed=u['v'][k]['a']!=u['v']['full']['a'],error=sq(u['v'][k]['p'],u['y']),representation=sq(u['v'][k]['z'],u['v']['full']['z'])) for u in matched]) for k in matched[0]['v']}
 def closed(k):
  return avg([dict(mse=sq(r['p'],r['y']),chosen=sq(r['p'][r['a']],r['y'][r['a']]),changed=r['native']!=r['a'],difference=r['a']!=v['arms']['removed']['rows'][j]['a'],lateMinusEarly=sq(v['arms'][k]['rows'][j%6+6]['p'],v['arms'][k]['rows'][j%6+6]['y'])-sq(v['arms'][k]['rows'][j%6]['p'],v['arms'][k]['rows'][j%6]['y'])) for v in fork for j,r in enumerate(v['arms'][k]['rows'])])
 x['SELF_REGULATION']={k:closed(k) for k in fork[0]['arms']}
 primary['regulate']=x['SELF_REGULATION']['removed']['mse']-x['SELF_REGULATION']['full']['mse']
 paths=readX(X/'paths',n)['rows']
 def path(k):
  return avg([dict(action=v['a']!=z['a'],recall=v['retrieved']!=z['retrieved'],error=v['err'],symbol=v['token']!=z['token'],**{a:sq(v[a],z[a]) for a in ['vision','reg','pred','score','att','memoryNorm','transition','world']}) for path in paths for v,z in zip(path[k],path['full'])])
 cuts={k:path(k) for k in paths[0]}
 eligible=[path for path in paths if path['full'][0]['score'].count(max(path['full'][0]['score']))==1]
 changed=sum(path['reg'][0]['a']!=path['full'][0]['a'] for path in eligible)
 primary['nonTie']=changed/max(1,len(eligible))
 x['AFFECTIVE_DYNAMICS']=dict(eligible=len(eligible),changed=changed,**{k:cuts[k] for k in ('reg','fast','slow')})
 x['CONTINUITY']={k:v for k,v in cuts.items() if k not in ('reg','fast','slow')}
 cand=[]
 for i,log in enumerate(logs):
  j=next((t for t,v in enumerate(log) if v['est'][0][0]<.25 and v['error']>1),None)
  z=next((t for t,v in enumerate(fork[i]['arms']['full']['rows']) if v['native']!=v['a']),None)
  cand.append(dict(branch=i,firstLowAccurateWarning=j,firstProposalChange=z,ref=n))
 return x,primary,cand
if __name__=='__main__':
 rows=[];effects=[];nov=[]
 for n in cfg['parents']:
  control();x,p,c=evaluate(n);rows.append(x);effects.append(p);nov.extend(c)
 for k in rows[0]:
  a=[v[k] for v in rows];put(k+'_X.json',dict(summary=group(a),rows=a,seeds=cfg['seeds'],p='Uncorrected descriptive sign only. See RESULTS_X for primary tests.'))
 st={k:stats([v[k] for v in effects],7) for k in cfg['primary']}
 w=int(sum(v['blind256'] for v in effects))
 st['blind256']['p']=min(1,7*sum(comb(32,j)*5**(32-j) for j in range(w,33))/6**32)
 put('NOVELTY_X.json',dict(candidates=nov,confirmed=False,limits='Read-only index of low confidence followed by actual miss and mixture-induced choice differences. No claim of intent.'))
 put('RESULTS_X.json',dict(summary=st,rows=effects,parents=cfg['parents'],seeds=cfg['seeds'],protocol=sha(root/'PROTOCOL_X.json')))
 print(st)

