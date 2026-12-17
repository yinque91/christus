import unittest
from runtime10 import *
from migrate10 import load as read_json
from view10 import inspect_wire
class Mechanisms(unittest.TestCase):
 def test_frozen(self):
  for p,h in read_json(ROOT/'lock10.json').items():self.assertEqual(h,sha(ROOT/p))
 def test_identity(self):
  base=read_json(ROOT/'origin10.json');u=read_json(STATE/'unified_subject.json')
  self.assertGreaterEqual(u['step'],4497);self.assertEqual(base['identity'],u['subject_id'])
  with sqlite3.connect((STATE/'long02.db').as_uri()+'?mode=ro&immutable=1',uri=True) as a,sqlite3.connect((ROOT.parent/'Inquiry09B/live/long02.db').as_uri()+'?mode=ro&immutable=1',uri=True) as b:
   for x,y in zip(a.execute('select * from observed order by seq limit 3540'),b.execute('select * from observed order by seq'),strict=True):self.assertEqual(x,y)
   self.assertEqual(b.execute('select count(*) from observed').fetchone()[0],3540)
 def test_packets(self):
  for shape in [(4,),(5,8),(3,10,12)]:
   x=np.arange(np.prod(shape)).reshape(shape)
   self.assertTrue(np.array_equal(x,Packet.decode(Packet(10,1,2,1,.25,x).encode()).body))
  with self.assertRaises(ValueError):Packet.decode(bytes(64))
  with self.assertRaises(ValueError):Packet(1,1,2,1,.2,np.array([np.nan])).encode()
 def test_disconnect(self):
  for k in range(10):
   b=baseline();b.off=(k,);b.prepare(pixels(archive()[0]))
   self.assertFalse(b.net.wire[k].any() or b.net.wire[:,k].any())
 def test_directional(self):
  b=baseline();b.prepare(pixels(archive()[0]))
  self.assertFalse(np.array_equal(b.net.wire[V,M],b.net.wire[V,A]))
  self.assertTrue(b.net.count[H]>0)
 def test_intervention(self):
  r=read_json(data/'paired.json')
  self.assertEqual(len(r['controls']),200)
  self.assertEqual(len(r['samples']),40)
  self.assertTrue(all(r['role']=='active' or r['result']['step'] is None for r in r['samples']))
 def test_replay(self):
  for x in read_json(data/'paired.json')['samples']:
   if x['role']!='active':continue
   d=x['decision'];b=Cortex.restore(d['state']);p=pixels(d['image']);b.prepare(p)
   self.assertEqual(d['choice'],b.select(targets(p))[0])
   self.assertEqual(len(inspect_wire(ROOT/d['packets'])),10)
 def test_legacy(self):
  from christus_hybrid_local.inquiry09 import bits
  self.assertEqual(bits(.5,{'x':1.},{'x':1.}),0.)
  self.assertGreater(bits(.5,{'x':1.,'y':0.},{'x':0.,'y':1.}),0.)
 def test_wait(self):
  self.assertEqual(targets(np.zeros((60,96))),[[0,0,0]])
 def test_action_boundary(self):
  with self.assertRaises(PermissionError):act(None,[2,1281,5])
 def test_language_scope(self):
  e=read_json(data/'E08.json')
  self.assertFalse(e['authority'])
  self.assertEqual(e['calls'],1)
 def test_controls(self):
  self.assertTrue(all((ROOT/(n+'.bat')).exists() for n in ('START','STOP','PAUSE','RESUME','VIEW')))
if __name__=='__main__':unittest.main(verbosity=2)
