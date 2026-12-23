from stress import *
import unittest,ast
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):verify();cls.state=parents()
 def test_lineage(self):
  b,c,h=self.state
  self.assertEqual(c.step_index,4549);self.assertEqual(b.cycle,90)
  self.assertEqual(hashfile(ROOT/'live/long02.db'),xs(ROOT/'lineage.json')['ledger'])
 def test_frozen(self):
  b,c,h=self.state;p=Probe(b,c,'D');d=p.b.params();g=Bench(999,1,1)
  for j in range(4):
   pair=g.sample();o=p.observe(pair);p.accept(o,2,g.apply(2),str(j))
  self.assertEqual(d,p.b.params());self.assertFalse(p.bank.ids)
 def test_blind(self):
  p=Probe(*self.state[:2],'B');g=Bench(700,1,2)
  for j in range(14):
   o=p.observe(g.sample());p.accept(o,3,g.apply(3),str(j))
   self.assertEqual(float(np.ptp(o[4]['pred'],axis=0).max()),0.)
 def test_no_engine_import(self):
  for name in ('formation.py','regime.py'):
   tree=ast.parse((ROOT/name).read_text('utf-8-sig'))
   for node in ast.walk(tree):
    if isinstance(node,ast.ImportFrom):self.assertIn(node.module,['mechanisms'])
    if isinstance(node,ast.Import):self.assertTrue(all(k.name in ('numpy','copy') for k in node.names))
 def test_no_hidden_input(self):
  p=Probe(*self.state[:2],'A');g=Bench(777,1,22)
  pair=g.sample();a=p.observe(pair,True)
  g.truth['effects']*=0;g.table*=0;g.outcome*=0
  b=p.observe(pair,True)
  self.assertTrue(np.array_equal(a[4]['score'],b[4]['score']) and a[-2]==b[-2])
 def test_unchanged_tests(self):
  p=Probe(*self.state[:2],'A');g=Bench(777,2,777)
  saved=(p.b.params(),p.c.step_index,encode(vars(p.bank)))
  for _ in range(5):p.observe(g.sample(),True)
  self.assertEqual(saved,(p.b.params(),p.c.step_index,encode(vars(p.bank))))
 def test_twin_and_noop(self):
  w=Bench(56,0,3);w.sample()
  self.assertTrue(np.array_equal(w.apply(0),w.apply(0)))
  self.assertTrue(np.array_equal(w.outcome-w.outcome[0],w.truth['effects']))
 def test_regime_does_not_overwrite(self):
  seed=96022;index=read(ROOT/f'paired2/{seed}.json')
  with zipfile.ZipFile(ROOT/'paired2'/index['file']) as z:q=recover(z,self.state)
  before=encode(vars(q.bank));o=q.observe(Bench(2,0,1).sample(),True)
  revised(q.bank,o[1],o[2],4);split(q.bank)
  self.assertEqual(before,encode(vars(q.bank)))
 def test_z_denied(self):
  self.assertFalse(blocked)
  with self.assertRaises(PermissionError):LocalCognitiveEngine()
  with self.assertRaises(PermissionError):sys.audit('socket.connect',None,())
if __name__=='__main__':unittest.main(verbosity=2)

