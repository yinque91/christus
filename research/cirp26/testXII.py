import experimentXII
from restXII import *
import unittest
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.p=origin();cls.d=get11(161000);cls.q=load12('quiet',161000)['rows'][0]
  cls.a,cls.m,cls.r=restored(161000,0,cls.p,cls.d)
 def test_parent(self):
  self.assertEqual(self.a.c.step_index,5037);self.assertEqual(sha(root/'live/long02.db'),read('inheritX.json')['ledger'])
 def test_no_incoming(self):
  u,l=hist(self.d['branches'][0]);np.random.seed(9)
  a=autonomous(u,l,self.r,32)
  self.assertEqual(encode(a[0]),encode(self.q['runs']['active']['W']))
  self.assertEqual(self.a.c.step_index,5037)
 def test_offer(self):
  u,l=hist(self.d['branches'][0]);q=Recall(u,l,self.r)
  d,g,w,x=q.offers()
  for j in (0,80,219,int(g.argmax())):
   e=q.W+np.outer(q.step[j],d[j]);z=w.copy();z[j]=0
   true=z@np.mean((l-u@q.W)**2-(l-u@e)**2,axis=1)
   self.assertAlmostEqual(g[j],true,places=12)
 def test_idle(self):
  u,_=hist(self.d['branches'][0]);a=Recall(u,u@self.r.W,self.r)
  self.assertEqual(a.tick()['index'],-1)
 def test_no_alias(self):
  u,l=hist(self.d['branches'][0]);q=Recall(u,l,self.r)
  before=self.r.W.copy();q.tick()
  self.assertFalse(np.shares_memory(q.W,self.r.W));self.assertTrue(np.array_equal(before,self.r.W))
 def test_isolated_control(self):
  self.assertTrue(all(k==-1 for k in self.q['runs']['wait']['ix']))
  self.assertTrue(np.array_equal(self.q['runs']['wait']['W'][-1],self.r.W))
 def test_resume(self):
  a=reload9((DX/'end-161000-0.zip').read_bytes(),self.p)
  self.assertEqual(a.c.step_index,5061);self.assertEqual(len(a.bank.ids),496)
 def test_offline(self):self.assertFalse(blocked)
if __name__=='__main__':unittest.main(verbosity=2)

