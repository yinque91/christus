"""Reconstitute interrupted state from an immutable checkpoint and ordered evidence."""
from study import *
from register import verify
import unittest
def equal(a,b):assert np.array_equal(a,b)
def load(z,arm,t,base,core,rows):
 b=copy.deepcopy(base);c=copy.deepcopy(core)
 with np.load(io.BytesIO(z.read(arm+str(t)+'.npz')),allow_pickle=False) as a:
  c.load_state_arrays({k[5:]:a[k] for k in a.files if k.startswith('core_')})
  for k in a.files:
   if k.startswith('core_'):continue
   obj,name=(getattr(b,k.split('.')[0]),k.split('.')[1]) if '.' in k else (b,k)
   v=a[k];setattr(obj,name,v.item() if not v.ndim else tuple(map(int,v)) if name=='off' else v)
 return b,c
def reopen(seed,arm,t,state):
 info=read(ROOT/'formal'/f'{seed}.json');path=ROOT/'formal'/info['file']
 assert sha(path)==info['sha256']
 with zipfile.ZipFile(path) as z:
  b,c=load(z,arm,t,*state);r=Rival([] if arm=='F' else state[2][8:]);g=Scene(seed,0)
  for j in range(t):
   key=f'{seed}/{arm}/{j}'
   h=json.loads(z.read(key+'.before.json'));post=json.loads(z.read(key+'.after.json'))
   assert np.array_equal(g.frame(),h['frame'])
   if r.split is None and len(r.y)>=3:r.split=np.median(r.x,axis=0);r.limit=float(np.median(r.y))
   q=g.step(h['action']);assert np.array_equal(q,post['frame'])
   if arm not in 'BE':
    for term in h['policy']['proposals']:
     for mode in ['pool','context']:term[mode]={int(k):v for k,v in term[mode].items()}
    rev=r.update(h['policy'],np.array(h['frame'])/255.,h['options'],h['chosen'],q/255.,key)
    assert rev==post['revision'] and r.w==post['belief']
  return b,c,r,g
class Checks(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  verify();cls.saved=parents()
 def test_01_parent(self):
  self.assertEqual(self.saved[0].cycle,90)
  self.assertEqual(len(self.saved[2]),53)
  self.assertEqual(self.saved[1].step_index,4549)
 def test_02_evaluation(self):
  b=self.saved[0];p=self.saved[2][0][1]
  for kw in (dict(),dict(lag=True),dict(cut='attention'),dict(swap=Lab.restore(P/self.saved[2][9][4]))):
   trial(b,p,[1,32,32],**kw)
 def test_03_time(self):
  b=copy.deepcopy(self.saved[0]);p=self.saved[2][0][1]
  old=copy.deepcopy(b);other=1-p
  _,_,a=trial(b,p,[0,0,0]);_,_,d=trial(b,other,[0,0,0])
  self.assertGreater(np.linalg.norm(a.net.wire[V]-d.net.wire[V]),0)
  _,_,a=trial(old,p,[0,0,0],lag=True);_,_,d=trial(old,other,[0,0,0],lag=True)
  equal(a.net.wire,d.net.wire)
 def test_04_original_channel(self):
  b,c,_=self.saved
  x=copy.deepcopy(b);x.__class__=Cortex;y=copy.deepcopy(b)
  p=Scene(54,0).frame()/255.;x.prepare(p);y.prepare(p,lag=True)
  equal(x.select(targets(p))[1],y.select(targets(p))[1])
 def test_05_passive(self):
  b=copy.deepcopy(self.saved[0]);b.blind=True;b.prepare(self.saved[2][0][1],learn=False)
  equal(b.feature([1,225,333]),b.feature([4,47,751]))
 def test_06_restart(self):
  seed=71101;t=5;key=f'{seed}/A/{t}'
  b,c,r,g=reopen(seed,'A',t,self.saved)
  with zipfile.ZipFile(ROOT/'formal'/read(ROOT/'formal'/f'{seed}.json')['file']) as z:
   h=json.loads(z.read(key+'.before.json'));f=json.loads(z.read(key+'.after.json'))
   self.assertEqual(b.params(),h['before']);pic=g.frame()/255.;opts=targets(pic)
   b.prepare(pic);d=r.choose(b,pic,opts);a=opts[d['index']]
   self.assertEqual(a,h['action']);equal(b.net.wire,h['wire'])
   equal(d['scores'],h['policy']['scores'])
   before=g.p.copy();q=g.step(a);b.learn(a,q/255.,1.,float(np.linalg.norm(g.p-before)))
   corestep(c,b)
   self.assertEqual(b.params(),f['after']);post,core=load(z,'A',t+1,*self.saved)
   equal(c.h,core.h);equal(b.context,post.context)
 def test_07_blocked(self):
  import socket
  with self.assertRaises(PermissionError):LocalCognitiveEngine()
  with self.assertRaises(PermissionError):sys.audit('socket.connect',None,())
  self.assertEqual(len(blocked),2)
 def test_08_counterfactual_inputs(self):
  s=71101
  with zipfile.ZipFile(ROOT/'formal'/read(ROOT/'formal'/f'{s}.json')['file']) as z:
   for t in range(8):
    pre=[json.loads(z.read(f'{s}/{arm}/{t}.before.json')) for arm in 'ABEJT']
    for h in pre[1:]:
     self.assertEqual(pre[0]['frame'],h['frame']);self.assertEqual(pre[0]['options'],h['options'])
if __name__=='__main__':unittest.main(verbosity=2)


