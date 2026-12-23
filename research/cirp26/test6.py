import unittest
from base6 import *
from practice6 import incident,identify,practice,transfer,domains
from run6 import pilots,formal
from init6 import verify5
from units6 import Graph
class Integrity(unittest.TestCase):
 def test_01_parent(self):
  a=read('origin6.json');self.assertEqual(a['verify'],verify5());self.assertEqual(len(set(a['history'])),3596)
  self.assertEqual(sha(root/'live/long02.db'),a['ledger'])
 def test_02_separation(self):
  a=verify('PROTOCOL_VI.json');self.assertFalse(set(a['pilot'])&set(formal));self.assertEqual(len(set(map(pairid,formal))),32)
 def test_03_prior(self):
  rows=read('symmetry6.json')
  for arr in rows.values():
   self.assertEqual(sum(a['key']==3 for a in arr),4);self.assertTrue(all(a['tie'] for a in arr))
 def test_04_twins(self):
  for d in range(4):
   a,b=[incident(130090,8,k,d) for k in ('G0','G1')]
   self.assertEqual(encode(a),encode(b))
 def test_05_ad(self):
  for d in range(4):
   a,b=[incident(130090,6,k,d) for k in ('A','D')]
   self.assertTrue(np.array_equal(a[0],b[0]));self.assertTrue(np.array_equal(a[2][0][a[1]],b[2][0][b[1]]))
 def test_06_replay(self):
  d=get('main',pilots[0]);p=parent4(pairid(pilots[0]),parents());m,t=practice(pilots[0],p)
  self.assertEqual(encode(t),encode(d['training']))
  self.assertEqual(encode(d['agency']),encode(identify(pilots[0],m)))
  self.assertEqual(encode(d['transfer']),encode(transfer(pilots[0],m)))
 def test_07_acyclic(self):
  for n in formal:
   d=get('main',n)
   for i,h in enumerate(d['training']['graph']['nodes']):self.assertLess(max(h[:2]),20+i)
 def test_08_blind(self):
  for n in formal:
   d=get('main',n)
   for r in d['agency']:
    self.assertEqual([i['p'] for i in r['runs']['E']],[.5]*4)
    self.assertEqual([i['p'] for i in r['runs']['C']],[i['p'] for i in r['runs']['A']])
 def test_09_restoration(self):
  for n in formal:
   d=get('main',n)
   self.assertEqual(d['regulation']['restore'],d['regulation']['full'])
   self.assertTrue(all(r['pred']['restored']==r['pred']['full'] for r in d['transfer'].values()))
  for n in read('centers_protocol6.json')['seeds']:
   c=get('centers',n)['arms'];self.assertTrue(c['full']==c['restoreK'])
 def test_10_offline(self):
  with self.assertRaises(PermissionError):guard('socket.connect',())
  self.assertEqual(blocked,['denied']);blocked.clear()
if __name__=='__main__':unittest.main(verbosity=2)
