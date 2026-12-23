import unittest
from evaluate9 import *
from blind9 import match
class Checks(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.p=origin()
 def test_clone(self):
  q=copy.deepcopy(self.p);before=checkpoint(self.p)
  record(q,161000,0,0)
  self.assertEqual(self.p.c.step_index,4709)
  self.assertEqual(len(self.p.bank.ids),144)
  self.assertFalse(np.shares_memory(self.p.bank.loss,q.bank.loss))
 def test_environment(self):
  for t in range(36):
   self.assertTrue(np.array_equal(scene(161000,t,1)[1],scene(161000,t,2)[1]))
 def test_checkpoint(self):
  for t in (36,108):
   q=reload9((out/f'161000-0-{t}.zip').read_bytes(),self.p)
   d,_=load9(161000)
   self.assertEqual(encode(probe9(q,list(panel(161000)))),encode(d['data'][0]['probes'][0 if t==36 else 2]))
 def test_readonly(self):
  q=self.p;before=q.b.params(),encode(vars(q.bank)),q.c.step_index
  probe9(q,list(panel(161001)))
  self.assertEqual(before,(q.b.params(),encode(vars(q.bank)),q.c.step_index))
 def test_blind(self):
  a=np.arange(6).reshape(3,2)
  self.assertTrue(match(a,a)['unique'])
  self.assertFalse(match(a,a[::-1])['unique'])
  self.assertEqual(match(a,a*0)['n'],6)
 def test_continuation(self):
  d,_=load9(161000)
  for i,r in enumerate(d['data']):
   q=reload9((out/f'161000-{i}-36.zip').read_bytes(),self.p)
   self.assertEqual(encode(record(q,161000,36,i)),encode(r['log'][36]))
 def test_no_llm(self):self.assertEqual(blocked,[])
if __name__=='__main__':unittest.main(verbosity=2)

