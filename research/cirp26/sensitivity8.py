"""Secondary matched-input counterfactuals. No new fitting or policy feedback."""
from run8 import *
from meta8 import unroll,sig
def probe(d):
 a,b=d['streams']['evidence'][:2];e=np.array(a['e']);result={}
 for k in ('initial','learn','plain'):
  vals=[]
  for v in (a['v'],b['v']):
   z,h=unroll(d['params'][k],inputs(e,np.array(v)),k=='plain')
   vals.append(dict(confidence=np.mean(sig(abs(z[-1]))),recent=np.mean(sig(abs(z[-10:]))),gain=np.mean([k[-2][:,1]*2 for k in h[-10:]]),carry=np.mean([k[-2][:,0] for k in h[-10:]])))
  result[k]={j:vals[1][j]-vals[0][j] for j in vals[0]}
 result['learnedDelta']=result['learn']['recent']-result['initial']['recent']
 paths=d['active']['paths'];r=paths['learn']['rows']
 hits=[j for j in range(16,43) if r[j]['hit'] and r[j]['pre']]
 result['postHit']=dict(n=len(hits),changed=sum(r[i+1]['a']!=r[i]['a'] for i in hits),declined=sum(r[i]['w'][0]>r[i]['post'][0] for i in hits),newBest=sum(int(np.argmax(r[i]['post'])!=0) for i in hits))
 result['history']=dict(different=sum(z['a']!=z['alt'] for z in r[16:]),residual=np.mean([z['err'] for z in r[16:]]))
 for arm in ['learn','initial','original']:
  l=d['continued'][arm]['log'];a=np.array([x['gate'] for x in l])
  result['gate'+arm]=dict(carry=a[:,0].mean(),gain=2*a[:,1].mean(),gateSD=a[:,0].std(),peakWeight=np.mean([max(x['w']) for x in l]))
 return result
if __name__=='__main__':
 group=sys.argv[1];k='A' if group=='discovery' else 'C'
 rows=[]
 for n in check8()[group]:
  guard8();rows.append(probe(load8(k,'study',n)))
 summary=stat(rows);put(folder(k)/'sensitivity.json',dict(summary=summary,rows=rows,kind='post hoc descriptor-only intervention on recorded A, replacing nuisance stream with B. All signed observations and weights held fixed. Original arm gate summaries are unused shadow values.'))
 print(summary['learnedDelta'],summary['learn']['recent'],summary['postHit'])
