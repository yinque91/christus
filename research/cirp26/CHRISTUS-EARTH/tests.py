from habitat import *
import unittest,inspect
from plasticity import Trace
class Checks(unittest.TestCase):
 def test_balance(self):
  w=World(4,91)
  w.x[0]=[1,1];w.x[1]=[1.65,1];a=np.ones((4,7));w.step(a,0)
  self.assertTrue(w.moves);self.assertTrue(w.links);w.step(-a,0)
  self.assertNotIn((0,1),w.links)
  for _ in range(16):w.step(-a,0)
  self.assertLess(max(abs(w.residual())),1e-8)
 def test_local(self):
  w=World(2,30);w.x[:]=6;w.x[:3]=[[1,1],[2,1],[3,1]]
  b=Bodies(2);self.assertFalse(b.observe(w).any())
  x=b.observe(w);w.x[2,0]=4.5
  self.assertTrue(np.array_equal(x[0],b.sense(w)[0]))
  w.sound[1]=[1,1];self.assertGreater(b.sense(w)[0,40],0)
  self.assertEqual(b.sense(w,audio=False)[0,40],0)
 def test_capacity(self):
  d=Trace(1,4)
  for j in range(30):d.access(np.full((1,52),j/30))
  self.assertEqual(d.book.shape,(1,4,17));self.assertGreater(d.book.min(),.6)
 def test_independent(self):
  a=Habitat([0,0],777);b=Habitat([0,0],777)
  for _ in range(32):
   x,y=a.step(),b.step();self.assertTrue(np.array_equal(x['a'],y['a']))
  self.assertFalse(np.array_equal(a.d.core.weights[0],a.d.core.weights[1]))
  self.assertFalse(np.shares_memory(a.d.core.pre[0],a.d.core.pre[1]))
 def test_control(self):
  h=Habitat([9],455,mode='frozen');c=h.d.core
  for _ in range(12):h.step()
  self.assertTrue(np.array_equal(c.initial,c.weights[0]))
  self.assertTrue(np.array_equal(c.pre0,c.pre[0]))
 def test_resume(self):
  a=Habitat.restore(DATA/'state6b.npz')
  with np.load(DATA/'future6b.npz') as z:
   m=metrics([a.step() for _ in range(8)])
   for k,v in m.items():self.assertTrue(np.array_equal(z[k],v),k)
 def test_policy(self):
  for name in ('body','core','world','plasticity','habitat'):
   code=(ROOT/(name+'.py')).read_text('utf-8-sig')
   self.assertFalse(any(label in code for label in ('REFLECT','QUERY','PROBE','RELEASE','PRACTICE','SHELVE','reward','qwen','get_goal')))
if __name__=='__main__':unittest.main()
