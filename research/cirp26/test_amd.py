import ast,unittest
from channels4 import *
from methods4 import evaluate,outputs
from retention4 import rebuild
class Test(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  verify4();cls.base=parents();cls.orig=parent4(96021,cls.base)
 def test_01_continuity(self):
  p,s=self.orig
  self.assertEqual(p.c.step_index,4613);self.assertEqual(len(p.bank.ids),48)
  self.assertEqual(len(s.events),16);self.assertEqual(self.base[1].step_index,4549)
  self.assertEqual(read4(ROOT/'inheritance4.json')['entries'],3596)
 def test_02_limits(self):
  tree=ast.parse((ROOT/'methods4.py').read_text('utf-8-sig'))
  for n in ast.walk(tree):
   if isinstance(n,ast.ImportFrom):self.assertIn(n.module,['inquiry3','formation','cirp'])
   if isinstance(n,ast.Import):self.assertEqual([x.name for x in n.names],['numpy'])
   if isinstance(n,ast.Name):self.assertNotIn(n.id,['exec','eval','compile','open','oracle','role','kind','layout','build'])
  with self.assertRaises(ValueError):evaluate((99,0,1),np.ones((1,2,2)),{})
 def test_03_alias(self):
  a=build(96021,'C',0,120,0,2140);b=build(96021,'C',0,120,1,2140)
  self.assertTrue(all(np.array_equal(u,v) for u,v in zip(a[0],b[0])))
  self.assertTrue(np.array_equal(a[1],b[1]))
 def test_04_additional_evidence(self):
  a=build(96021,'B',1,120,0,2150);b=build(96021,'B',1,120,1,2150)
  self.assertTrue(np.array_equal(a[1][0],b[1][0]))
  self.assertTrue(np.any(a[1][1:]!=b[1][1:]))
 def test_05_freeze(self):
  p,s=copy.deepcopy(self.orig);lib=Library();r=build(96021,'A',1,160,1,2160)
  before=p.b.params(),p.c.step_index,encode(vars(s))
  one(p,s,lib,'A',r[0],lambda i:r[1][i],False)
  self.assertEqual(before,(p.b.params(),p.c.step_index,encode(vars(s))))
 def test_06_recovery(self):
  with source4(96021) as z:
   name='arms/A/cycle24'
   b,s=rebuild(z,name,self.base,self.orig[1])
   from verify11 import load
   _,c=load(z,name,'',*self.base)
   p=copy.deepcopy(self.orig[0]);p.b=b;p.c=c
   lib=Library()
   from analysis4 import forest
   lib.bank=forest(loadz(z,'arms/A/final')['bank'])
   pre,out=stream(z,'novel')[0];record=one(p,s,lib,'A',pre,lambda i:out[i],False)
   ref=loadz(z,'arms/A/test')[0]
   self.assertEqual(record['steps'],ref['steps']);self.assertEqual(record['evidence'][-1]['p'],ref['evidence'][-1]['p'])
 def test_07_gate(self):
  x=np.random.default_rng(119).normal(size=(11,10,2));x[:,0]=x[:,3]-x[:,4]
  v=plan([0],x,{0:x[0,0]},'A',None,list(range(1,11)))
  self.assertAlmostEqual(v['posterior'],.5,places=10)
  self.assertEqual(v['raw'],1.)
 def test_08_data_isolation(self):
  p,s=self.orig;a=build(96021,'B',0,120,0,3150)
  x,_=senses(a[0],s,p.b);trees=[0,1,2,3]
  y0=sight(a[1][0])[:2]-sight(a[0][0][0,1])[:2]
  d=plan(trees,x,{0:y0},'A',p.b,list(range(1,11)))
  a[2][:]=0;a[1][1:]=0
  d2=plan(trees,x,{0:y0},'A',p.b,list(range(1,11)))
  self.assertEqual(d['proposal'],d2['proposal']);self.assertEqual(d['posterior'],d2['posterior'])
 def test_09_baseline(self):
  with source4(96021) as z:
   a=loadz(z,'arms/A/test');f=loadz(z,'arms/F/test')
   self.assertEqual(choices(a),choices(f))
   self.assertTrue(all(v['params'][0]==v['params'][1] for v in loadz(z,'arms/H/train')))
 def test_10_llm(self):
  self.assertFalse(blocked)
  with self.assertRaises(PermissionError):LocalCognitiveEngine()
  with self.assertRaises(PermissionError):sys.audit('socket.connect',None,())
if __name__=='__main__':unittest.main(verbosity=2)

