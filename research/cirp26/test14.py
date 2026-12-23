from formal14 import *
def check_all():
 cfg=cfg14();count=Counter()
 for n,s in zip(cfg['parents'],cfg['seeds']):
  verifyIndex(n)
  for i in range(3):
   x=getgz(base14/f'{n}-{i}.gz')
   assert set(x)==set(cfg['arms'])
   with np.load(base14/f'{n}-{i}.npz') as b:
    for k,d in x.items():
     events=d['events'];assert len(events)==cfg['N']
     assert b[k].shape==(61,264) and np.isfinite(b[k]).all()
     assert np.array_equal(b[k][-1],np.array(d['end']['h'],dtype='float32'))
     if k=='freeze':assert np.all(b[k]==b[k][0])
     pending=[]
     for t,e in enumerate(events):
      name,a,Q,after,meta,ob,learn,forecast=e[:8]
      assert bool(ob)==(name in ('PROBE','PRACTICE'))
      if k=='noQ':assert not Q and not after
      if k=='noWrite':assert not e[11]
      if k=='noRecord':assert e[-1]==events[0][-1]
      if name=='SHELVE':assert Q['active'] and not after['active']
      if name=='RELEASE':assert Q['active'] and after is None
      if t:assert Q==events[t-1][3]
      if ob:
       assert [a[0] for a in learn]==pending
       pending=[]
       assert np.allclose(risk(np.array(ob[2]),np.array(ob[3])),ob[4])
      else:assert not learn
      if ob or name=='REEVALUATE':pending.append(t)
      count['slots']+=1
     assert [a[0] for a in d['end']['pending']]==pending
     count['arms']+=1
 assert not blocked
 print(count);put('TESTS_XIV.json',count)
if __name__=='__main__':check_all()
