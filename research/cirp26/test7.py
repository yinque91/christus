import unittest
from run7 import *
from revision7.learner import mixeval
from revision7.uncertainty import Calibrator,design
class Regression(unittest.TestCase):
 def test01_integrity(self):
  verify7('core_protocol7.json');verify7('PROTOCOL_VII.json')
  d=read('ORIGIN_VII.json')
  self.assertEqual(sha(root/'live/long02.db'),d['ledger'])
  self.assertEqual(sum(v['nodes'] for v in d['snap'].values()),178)
 def test02_parents(self):
  self.assertFalse(set(pilots)&set(seeds));self.assertEqual(len(set(map(pid,seeds))),32)
  p=restore7(seeds[0],parents());self.assertEqual(p.c.step_index,4709)
 def test03_nonmutating_eval(self):
  m=old(0);q=Rival(m);e=probe(140012,'A',m,217);orig=encode(q.snapshot());x,h,p,other,y=e
  v=evaluate(q,e)
  self.assertEqual(encode(q.snapshot()),orig)
  self.assertTrue(np.allclose(v['p'][0],q.candidates(p[0],x[0])['result']))
 def test04_no_future(self):
  q=Calibrator();p=np.array([.8,.83]);a=q.predict(p)
  b=copy.deepcopy(q);b.learn(a,0);q.learn(a,1)
  self.assertNotEqual(q.predict(p)['p'],b.predict(p)['p'])
 def test05_replay(self):
  # independent Python process, repeat one calibration trace only
  n=pilots[0];r=fetch('study',n)
  self.assertEqual(encode(run17(n)),encode(r['E17']))
  self.assertEqual(encode(inadequacy(n,old(n))),encode(r['E16']))
  self.assertEqual(encode(blind(n,old(n))),encode(r['replay']))
 def test06_identity(self):
  d=fetch('core',141024);self.assertEqual(d['A'],d['J'])
  self.assertTrue(all(np.linalg.norm(v['core'])==0 for v in d['D']['rows']))
 def test07_no_reset(self):
  d=fetch('study',seeds[0]);self.assertEqual([v['state']['t'] for v in d['E19']['full']['phases']],[48,96,144,192,240,288])
  self.assertTrue(all(q['paths']['noCore']==q['paths']['full'] for q in d['E17']))
 def test08_choice_budget(self):
  d=fetch('study',seeds[0])
  for q in d['E17']:
   for a,v in q['paths'].items():
    self.assertEqual(len(v),5)
    for r in v:self.assertEqual(len(r['sequence']),2)
   self.assertEqual([v['ix'] for v in q['paths']['passive']],[v['ix'] for v in q['paths']['full']])
 def test09_offline(self):
  with self.assertRaises(PermissionError):guard('socket.connect',())
  self.assertEqual(blocked,['denied']);blocked.clear()
if __name__=='__main__':unittest.main(verbosity=2)
