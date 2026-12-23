"""Counterfactual use of regulation, prior performance and learned history on identical inputs."""
from scoreXI import *
def calc(d):
 result=[];raw=[]
 for i,b in enumerate(d['branches']):
  peer=d['branches'][(i+1)%3]
  r=Router()
  for u,l in b['training']:r.update(np.array(u),np.array(l))
  rows=b['arms']['full']['rows']
  for t,q in enumerate(rows):
   u=np.array(q['u']);l=np.array(q['loss']);k=q['k'];res={}
   for name,sl in [('reg',slice(11,17)),('ability',slice(17,21)),('last',slice(21,24)),('inside',slice(11,24))]:
    x=u.copy();x[sl]=peer['arms']['full']['rows'][t]['u'][sl];z,f=r.decision(x,'full')
    res[name]=dict(changed=k!=z,benefit=l[z]-l[k])
   result.append(res);r.update(u,l)
   raw.append(dict(i=i,t=t,res=res))
 return reduce11(result,np.mean),raw
if __name__=='__main__':
 vals=[];trace=[]
 for n in read('PROTOCOL_XI.json')['parents']:
  a,b=calc(get11(n));vals.append(a);trace.append(b)
 put('PROCESS_XI.json',dict(rows=vals,summary=reduce11(vals,stats),trace=trace))

