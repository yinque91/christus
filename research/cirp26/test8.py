import unittest
from run8 import *
from compat8 import unpack,pack,matched
from meta8 import objective,unroll
from minimal8 import Dynamics
class Phase8(unittest.TestCase):
 def test01_inherit(self):
  d=read('ORIGIN_VIII.json')
  self.assertEqual(sha(root/'live/long02.db'),d['ledger'])
  self.assertEqual(sha(root/'regression7.log'),d['priorRegression'])
  self.assertIn('FAILED (failures=1)',(root/'regression7.log').read_text('utf-8-sig'))
  self.assertEqual([d[k] for k in ('step','entries','hits','observed','records','held','relapse')],[4549,3596,82,337,3840,384,22])
 def test02_compat(self):
  v=dict(ix=1,after=[.5,.5]);q=dict(**v,cuts={'visit':3})
  self.assertTrue(matched([v],[q]))
  for k in [v,q,dict(**v,cuts={})]:self.assertEqual(pack(*unpack(k)),k)
  with self.assertRaises(ValueError):unpack(dict(**v,cuts=[]))
 def test03_detect_changes(self):
  row=dict(ix=1,after=[.3,.7],y=0,cuts={})
  for alt in (dict(ix=2),dict(after=[.4,.6]),dict(y=1),dict(extra=0)):
   self.assertFalse(matched([row],[{**row,**alt}]))
  self.assertFalse(matched([row],[]))
 def test04_historical(self):
  history=fetch('study',142016)
  self.assertEqual([v['state']['t'] for v in history['E19']['full']['phases']],[48,96,144,192,240,288])
  for event in history['E17']:
   a,b=event['paths']['noCore'],event['paths']['full']
   self.assertTrue(matched(a,b))
   for x,y in zip(a,b):
    self.assertEqual(len(unpack(x)[1]['data']),0)
    self.assertEqual(len(unpack(y)[1]['data']),4)
 def test05_no_future(self):
  w=init(1);x,y=next(training(2,1))
  a=unroll(w,x)[0];x[8:]=0;b=unroll(w,x)[0]
  self.assertTrue(np.array_equal(a[:8],b[:8]))
  self.assertFalse(np.array_equal(a[8:],b[8:]))
 def test06_gradient(self):
  x,y=next(training(1,1))
  for ordinary in (True,False):
   w=init(20);_,gr=objective(w,x,y,ordinary)
   for j,k in [(0,(4,2)),(1,(7,0)),(0,(12,1)),(1,(2,1))]:
    w[j][k]+=1e-5;u=objective(w,x,y,ordinary)[0]
    w[j][k]-=2e-5;v=objective(w,x,y,ordinary)[0];w[j][k]+=1e-5
    self.assertAlmostEqual(gr[j][k],(u-v)/2e-5,places=7)
 def test07_precision(self):
  d=read('CIRP15-A/E20.json')
  self.assertEqual(len(d['rows']),82)
  self.assertAlmostEqual(d['rows'][0]['v'][0],.9999999860700741,places=12)
  self.assertTrue(all(r['clip']==0 for r in d['rows']))
 def test08_isolation(self):
  m=old(1);q=readback(1,m);z=readback(1,m);q.W.fill(100)
  self.assertFalse(np.shares_memory(z.W,q.W));self.assertNotEqual(q.W.mean(),z.W.mean())
  cfg=check8();a=set(cfg['discovery']);b=set(cfg['confirmation']);self.assertFalse(a&b or (a|b)&set(pilots))
  self.assertEqual(len(set(map(pid,a))),32)
 def test09_preconditions(self):
  d=events(45,23,'ABCDEFGH',90,0)
  for u in d:self.assertTrue(np.array_equal(u['e'][:21],d[0]['e'][:21]))
 def test10_core(self):
  d=load8('B','core',151008);s,t,z=d['snapshots']
  self.assertEqual(s['D']['w'],z['D']['w']);self.assertEqual(t['C']['w'],z['C']['w'])
  self.assertNotEqual(s['C']['w'],t['C']['w'])
  self.assertEqual(s['D']['w'],s['C']['w'])
 def test11_restore(self):
  a=load8('A','study',151008)
  for r in a['continued'].values():
   self.assertEqual(len(r['log']),240);self.assertEqual(r['log'][-1]['t'],528)
   for p in r['probes']:self.assertEqual(p['tests']['full'],p['tests']['restore'])
 def test12_guard(self):
  with self.assertRaises(PermissionError):guard('socket.connect',())
  self.assertEqual(blocked,['denied']);blocked.clear()
if __name__=='__main__':unittest.main(verbosity=2)

