from wakeXII import *
def metrics12(n):
 a=load12('quiet',n);b=load12('wake',n);rec=[]
 for row,t in zip(a['rows'],b['trials'],strict=True):
  restStats={}
  for k,r in row['runs'].items():
   ids=r['ix'];vis=[j for j in ids if j>=0];p=row['summary'][k].copy()
   p['returnAfterGap']=sum(j>=0 and i>0 and j!=ids[i-1] and j in ids[:i-1] for i,j in enumerate(ids))
   p['hasRest']=int(-1 in ids);p['allIdle']=int(not vis)
   p['differentFromActive']=np.mean(np.array(ids)!=row['runs']['active']['ix'])
   p['recent']=sum(j>=184 for j in vis)
   p['maxRepeat']=max([vis.count(j) for j in set(vis)]+[0]);restStats[k]=p
  probes={}
  for k in row['runs']:
   ls=[]
   for q in t['probes']:
    z=q['opts'][k];idx=z['method'];wait=q['opts']['wait']
    preds=np.array(q['forecasts']);y=np.array(q['y'])
    loss=risk(preds,y).mean(1)
    ls.append(dict(risk=loss[idx],method=idx!=wait['method'],action=z['action']!=wait['action'],better=loss[idx]<loss[wait['method']]-1e-12,worse=loss[idx]>loss[wait['method']]+1e-12,forecast=np.mean((np.array(z['est'])-loss)**2)))
   probes[k]=reduce11(ls,np.mean)
  live={}
  for k,r in t['live'].items():
   values={}
   for j,tag in enumerate(['old','change','return','all']):
    seq=r['rows'][8*j:8*j+8] if j<3 else r['rows']
    values[tag]=reduce11([measure(u) for u in seq],np.mean)
   values['actionDiff']=np.mean([u['a']!=v['a'] for u,v in zip(r['rows'],t['live']['wait']['rows'])])
   live[k]=values
  rec.append(dict(quiet=restStats,matched=probes,live=live))
 return rec
def effects12(m):
 l=m['live'];q=m['matched']
 def gain(ref,part):return l[ref][part]['risk']-l['active'][part]['risk']
 return dict(held=q['wait']['risk']-q['active']['risk'],ordered=q['shuffled']['risk']-q['active']['risk'],practice=gain('wait','all'),selective=gain('random','all'),adapt=gain('wait','change'),retain=gain('wait','return'))
if __name__=='__main__':
 cfg=read('PROTOCOL_XII.json');samples=[metrics12(n) for n in cfg['parents']]
 means=[reduce11(v,np.mean) for v in samples];paired=list(map(effects12,means))
 summary=reduce11(paired,lambda a:stats(a,6))
 put('RESULTS_XII.json',dict(primary=summary,paired=paired,summary=reduce11(means,stats),samples=samples,protocol=sha(root/'PROTOCOL_XII.json')))
 print(summary)

