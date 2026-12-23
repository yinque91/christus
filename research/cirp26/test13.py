from readonly13 import *
from collections import Counter
def test():
 assert __debug__
 cfg=read('PROTOCOL_XIII.json');tot=Counter()
 for n in cfg['parents']:
  coreGuard();rec=load13('rest',n);pr=load13('probe',n)
  for i,a in enumerate(rec['logs']):
   d=readonly(n,i);r,h=roll(d,Port(d),192,'A',12345678)
   assert json.loads(encode(r))==a['A']
   assert all(not active(e) for e in a['B']['events'])
   for k in ('randomPause','J','outside'):assert sum(map(active,a[k]['events']))==sum(map(active,r['events']))
   assert not any(mem(e) for e in a['D']['events'])
   assert not any(e[0]=='QUERY' for e in a['noQ']['events'])
   assert bool(pr[i])==bool(r['requests'])
   if pr[i]:assert pr[i]['own']['action']==r['requests'][0][2]
   tot['checked']+=1
 assert not blocked
 print(tot);put('TESTS_XIII.json',tot)
if __name__=='__main__':test()
