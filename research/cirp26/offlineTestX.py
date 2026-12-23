from causalX import *
import unittest
class T(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.base=origin()
  cls.d=readX(X,161000)
 def test_origin(self):
  self.assertEqual(self.base.c.step_index,4709)
  self.assertEqual(read('inheritX.json')['stats']['snapshots'],192)
 def test_features(self):
  d,_=load9(161000);m=initModels(d['data'][0]['log'])[0]
  for r in self.d['log'][0]:
   z=m.predict(np.array(r['x']),np.array(r['reg']),np.array(r['pred']))[0]
   self.assertTrue(np.allclose(z,r['est'][0],atol=1e-12,rtol=0))
   feed(m,r)
 def test_restore(self):
  q=reload9((X/'161000-0.zip').read_bytes(),self.base)
  self.assertEqual(q.c.step_index,5001)
  self.assertEqual(encode(probe9(q,list(fresh(self.d['seed'])))),encode(self.d['probes'][-1][0]))
 def test_offline(self):
  self.assertFalse(blocked)
 def test_blind(self):
  a=np.eye(3);self.assertTrue(match(a,a)['unique']);self.assertFalse(match(a,a[::-1])['unique'])
 def test_noSharing(self):
  a,b=[starting(161000,i,self.base) for i in range(2)]
  for h,j in [(a.b.reg.fast,b.b.reg.fast),(a.b.mem.keys,b.b.mem.keys),(a.c.h,b.c.h),(a.bank.loss,b.bank.loss)]:self.assertFalse(np.shares_memory(h,j))
 def test_donor(self):
  v=readX(Y,161000)['log'][0]['matched']
  for r in v:self.assertEqual(r['v']['full'],r['v']['restore'])
 def test_anonymous(self):
  e=readX(X/'other',161000)['events']
  self.assertEqual(len({tuple(r['order']) for r in e}),6)
  self.assertTrue(all(abs(r['clone'][0]-1/3)<1e-10 for r in e))
if __name__=='__main__':unittest.main(verbosity=2)


