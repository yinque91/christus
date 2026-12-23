from readonly13 import *
from diagnose13 import checkwrites
from independent13 import methods
from collections import Counter
if __name__=='__main__':
 lines=Path('SHA256SUMS_XIII.txt').read_text('utf8').splitlines()
 for row in lines:
  h,f=row.split('  ',1);assert sha(Path(f))==h,f
 cfg=read('PROTOCOL_XIII.json');rows=[];pairs14=[];count=0
 for n in cfg['parents']:
  rec=load13('rest',n)['logs'];pr=load13('probe',n)
  for i,z in enumerate(rec):
   count+=len(z)
   data=readonly(n,i)
   a,h=roll(data,Port(data),192,'A',0)
   assert json.loads(encode(a))==z['A']
   d=checkwrites(data,z)
   u,l=data[3:5];d['E']=l[np.arange(244),(u@z['E']['W']).argmin(1)].mean()
   d['requested']=bool(pr[i]);rows.append(d)
   if d['query']:
    q=d['query'][0][0]
    pairs14.append(dict(n=n,i=i,first=q,ids=Counter(x[1] for x in d['query']),without=z['noQ']['requests'],withQ=a['requests'],after=Counter(x[0] for x in a['events'][q:]),preEqual=z['noQ']['events'][:q]==a['events'][:q]))
 results={k:np.mean([x[k] for x in rows]) for k in ['base','own','first','E','unique','writes']}
 print(count,len(pairs14),sum(x['requested'] for x in rows),results)
 put('AUDIT_XIV.json',dict(records=rows,questions=pairs14,means=results,arms=count,hashes=len(lines)))
