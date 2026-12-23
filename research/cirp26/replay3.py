from analyze3 import *
from collections import defaultdict
def main():
 validate();base=parents();episodes=0;traces=[];totals={a:Counter() for a in 'ABF'}
 ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
 for seed in read(ROOT/'design3.json')['seeds']:
  check();b=recover3(seed,base);idx=read(ROOT/f'formal3/{seed}.json')
  with zipfile.ZipFile(ROOT/'formal3'/idx['file']) as z:
   for k in 'ABCDEFUS':
    o=arr(z,k+'/input');t=arr(z,k+'/truth');x=o['features']
    h=arr(z,k+'/H/trace');p=copy.deepcopy(b);s=Search(p,'A',x[0])
    for arm in ('B','F','A'):
     r=arr(z,k+'/'+arm+'/trace');hashes=json.loads(z.read(k+'/'+arm+'/hashes.json'))
     for j,ix in enumerate(r['chosen']):
      m,a=divmod(int(ix),5);slot=m+j*4
      if k in 'ABCDEF':
       cnt=totals[arm];cnt['all']+=1;cnt['idle']+=int(a==0)
       ctr=not direction(h['pred'][j,m,a]-h['pred'][j,m,0],t['actions'][slot,a]) if a else False
       cnt['refutations']+=int(ctr)
      if arm!='A':continue
      assert np.max(abs(sense(o['pairs'][slot:slot+1])[0]-x[j,m]))<1e-10
      proposal=s.select(x[j],o['cost'][j*4:j*4+4],0,project(p.b,x[j]))
      assert proposal['choice']==ix and np.array_equal(s.mass,r['weights'][j])
      assert p.b.params()==hashes[j][0]
      before=holdout(s,x[j])[:,2:]
      note=apply3(p,s,o['pairs'][slot],x[j,m],a,r['after'][j])
      assert np.array_equal(p.b.net.wire,r['wire'][j]) and np.array_equal(p.c.h,r['core'][j])
      assert p.b.params()==hashes[j][1] and note['vote']==r['vote'][j]
      episodes+=1
      if j<15 and k in 'ABCDEF':
       # Exact same next offers, only remove latest update to the rival credibilities.
       sb=copy.deepcopy(s);sb.mass=r['weights'][j];sb.hit-=0.
       no=s.select(x[j+1],o['cost'][j*4+4:j*4+8],0,project(p.b,x[j+1]))
       alt=sb.select(x[j+1],o['cost'][j*4+4:j*4+8],0,project(p.b,x[j+1]))
       if no['choice']!=alt['choice']:
        traces.append(dict(seed=seed,domain=k,t=j,contradicted=bool(ctr),choice=int(no['choice']),alternate=int(alt['choice']),vote=note['vote'],KL=note['KL']))
    assert np.array_equal(s.mass,r['last'])
 assert not blocked
 out=dict(restored=episodes,counts=totals,posterior_only_changes=len(traces),after_refutations=sum(v['contradicted'] for v in traces))
 print(out);write(ROOT/'replay3.json',dict(**out,details=traces))
if __name__=='__main__':main()

