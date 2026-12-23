from run3 import *
from lock3 import validate
import ast,unittest
class Cases(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  validate();cls.state=parents();cls.p=recover3(96022,cls.state)
  cls.pairs=make(96022,'U',3998,4);cls.x=sense(cls.pairs[0])
 def test_01_parent(self):
  self.assertEqual(self.state[1].step_index,4549);self.assertEqual(self.p.c.step_index,4597)
  self.assertEqual(len(self.p.bank.ids),48)
  self.assertEqual(read(ROOT/'heritage3.json')['n'],3596)
 def test_02_senses(self):
  for pair,x in zip(self.pairs[0],self.x):self.assertLess(float(abs(sight(pair[1])-x[:8]).max()),1.e-8)
 def test_03_no_truth_import(self):
  tree=ast.parse((ROOT/'inquiry3.py').read_text('utf-8-sig'))
  for n in ast.walk(tree):
   if isinstance(n,ast.ImportFrom):self.assertIn(n.module,['itertools','formation'])
   if isinstance(n,ast.Import):self.assertTrue(all(a.name=='numpy' for a in n.names))
 def test_04_hidden(self):
  a=Search(self.p,'A',self.x);sensor=project(self.p.b,self.x)
  first=a.select(self.x,self.pairs[1],3,sensor)
  mirror=copy.deepcopy(self.pairs);mirror[2][:]*=-1;mirror[3][:]=0
  second=a.select(sense(mirror[0]),mirror[1],8,sensor)
  self.assertEqual(encode(first),encode(second))
 def test_05_nonmutating(self):
  a=Search(self.p,'A',self.x);before=encode(vars(a))
  holdout(a,self.x);self.assertEqual(before,encode(vars(a)))
 def test_06_freeze(self):
  p=copy.deepcopy(self.p);s=Search(p,'H',self.x);before=p.b.params(),holdout(s,self.x)
  apply3(p,s,self.pairs[0][1],self.x[1],2,result(self.pairs,1,2))
  self.assertEqual(before[0],p.b.params());self.assertTrue(np.array_equal(before[1],holdout(s,self.x)))
 def test_07_probability(self):
  s=Search(self.p,'A',self.x)
  for i in range(4):
   s.feedback(self.x[i],1,np.array([0,1]))
   self.assertAlmostEqual(s.mass.sum(),1.)
   p=s.view(self.x)[2];self.assertTrue((p>=0).all() and (p<=1).all())
 def test_08_no_memory(self):
  s=Search(self.p,'G',self.x)
  self.assertFalse(s.templates.any());self.assertFalse(s.ns.any())
 def test_09_clock(self):
  self.assertFalse(blocked)
  with self.assertRaises(PermissionError):LocalCognitiveEngine()
  with self.assertRaises(PermissionError):sys.audit('socket.connect',None,())
if __name__=='__main__':unittest.main(verbosity=2)

