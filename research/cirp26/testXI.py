from transferXI import *
import unittest
from verifyXI import calculate
class Test(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.parent=origin();cls.d=get11(161000)
 def test_parent(self):
  self.assertEqual(self.parent.c.step_index,4709)
  self.assertEqual(sha(root/'live/long02.db'),read('inheritX.json')['ledger'])
 def test_history(self):
  p,m,r,t=replay(161000,0,self.parent,readX(X,161000))
  self.assertEqual(encode(t),encode(self.d['branches'][0]['training']))
 def test_no_leakage(self):
  p,m,r,t=replay(161000,0,self.parent,readX(X,161000))
  pair,frames,tag=stimuli(self.d['seed'],36)[0]
  o=p.observe(pair);v,z=choose(p,o,m,r,'full')
  frames.reverse()
  w,_=choose(p,o,m,r,'full');self.assertEqual(encode(v),encode(w))
  self.assertEqual(v['a'],self.d['branches'][0]['arms']['full']['rows'][0]['a'])
 def test_isolation(self):
  q=[reload9((D11/f'161000-{i}.zip').read_bytes(),self.parent) for i in range(3)]
  self.assertTrue(all(x.c.step_index==5037 for x in q))
  self.assertFalse(np.shares_memory(q[0].bank.loss,q[1].bank.loss))
 def test_native(self):
  for branch in self.d['branches']:
   for a,b in zip(branch['arms']['passive']['rows'],branch['arms']['native']['rows']):
    self.assertEqual(a['a'],b['a']);self.assertEqual(a['base'],b['base'])
 def test_frozen(self):
  for b in self.d['branches']:self.assertEqual(b['initial'],b['arms']['frozen']['router'])
 def test_counterfactual(self):
  s,e=ablate(self.d);self.assertEqual(s['full']['different'],0)
 def test_score(self):
  vals=calculate(self.d);ref=effects(metrics(self.d))
  self.assertLess(max(abs(v-ref[k]) for k,v in vals.items()),1e-12)
 def test_zero(self):self.assertFalse(blocked)
if __name__=='__main__':unittest.main(verbosity=2)

