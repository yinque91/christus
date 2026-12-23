from ix import *
def stats(a,mult=1):
 a=np.array(a);w=int(sum(a>1e-12));l=int(sum(a< -1e-12));t=w+l
 half=2.04*a.std(ddof=1)/np.sqrt(len(a))
 return dict(mean=a.mean(),ci=[a.mean()-half,a.mean()+half],w=w,l=l,ties=len(a)-t,p=min(1,2*mult*sum(comb(t,i) for i in range(min(w,l)+1))/2**t))
def load9(n):
 idx=read(out/f'{n}.json')
 assert idx['protocol']==sha(root/'protocol9.json')
 for k,v in idx['files'].items():assert sha(out/k)==v
 with gzip.open(out/f'{n}.gz') as f:d=json.load(f)
 assert not d['llm'] and d['sham']
 return d,idx
def score(n):
 d,idx=load9(n)
 m=summary(d)
 assert all(abs(v-idx['metrics'][k])<1e-12 for k,v in m.items())
 d=d['data'];probes=[z['probes'][2] for z in d]
 x=np.asarray([[r['score'] for r in q] for q in probes])
 e=np.asarray([[np.mean((np.array(r['pred'])-r['y'])**2,1) for r in q] for q in probes])
 m['insight']=np.mean((x-x.mean(2,keepdims=True))*e)
 m['scoreTie']=np.mean([sum(r['score']==np.max(r['score']))>1 for q in probes for r in q])
 for tag in ('reg','loss','bank'):
  m[tag+'Recall']=np.mean([r['recall']!=s['recall'] for z in d for r,s in zip(z['probes'][2],z['cuts'][tag])])
 m['peak']=np.mean([max(np.ravel(r['weight'])) for z in d for r in z['log']])
 m['switch']=sum(len(set(np.argmax(r['weight']) for r in z['log']))>1 for z in d)
 m['regActionCount']=sum(r['a']!=s['a'] for z in d for r,s in zip(z['probes'][2],z['cuts']['reg']))
 m['tiedChanged']=sum(r['a']!=s['a'] and r['score'][r['a']]==r['score'][s['a']] for z in d for r,s in zip(z['probes'][2],z['cuts']['reg']))
 return m
if __name__=='__main__':
 cfg=read('protocol9.json')
 rows=[score(n) for n in cfg['seeds']]
 st={k:stats([x[k] for x in rows],5 if k in cfg['primary'] else 1) for k in rows[0]}
 put('RESULTS_IX.json',dict(summary=st,rows=rows))
 for k in cfg['primary']:print(k,st[k])
 print({k:round(float(x['mean']),8) for k,x in st.items()})

