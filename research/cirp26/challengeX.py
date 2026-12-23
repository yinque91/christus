from phaseX import *
from causalX import recover
from world2 import draw
Vdir=X/'challenge';Vdir.mkdir(exist_ok=True)
def test(n,s,parent):
 data=readX(X,n)
 ps=[reload9((X/f'{n}-{i}.zip').read_bytes(),parent) for i in range(3)]
 ms=[recover(v[0],0) for v in data['snap'][-1]]
 trials=[]
 for j in range(4):
  w,base=world(s,2500+j,0);shape,r,tone,bg=w.args
  for i,p in enumerate(ps):
   seen=[]
   for k in ['base','tone','place','shape','frequency','order','limitedEye','limitedMotor','otherMemory','noCore']:
    q=copy.deepcopy(p);args=(1 if k=='shape' else 0,r, (tone+82 if tone<180 else tone-82) if k=='tone' else tone,bg)
    offset=np.array([6,0]) if k=='place' else np.zeros(2)
    pair=np.stack([draw(pos+offset,*args) for pos in (w.truth['p']-w.truth['v'],w.truth['p'])])
    if k=='limitedEye':pair=np.repeat(np.repeat(pair[:,::3,::3],3,axis=1),3,axis=2)
    if k=='noCore':q.b.core.fill(0)
    if k=='otherMemory':q.bank=copy.deepcopy(ps[(i+1)%3].bank)
    if k in ('order','frequency'):
     for key in ('x','act','drift','ids','y'):
      a=getattr(q.bank,key)
      setattr(q.bank,key,a[::-1] if k=='order' else a+a[144:180])
    o=q.observe(pair,True);a=o[5]
    y=sight(draw(w.outcome[0 if k=='limitedMotor' and a>2 else a]+offset,*args))[:2]-sight(pair[1])[:2]
    pred=o[4]['pred'];est=ms[i].predict(o[1],o[0].reg.project(),pred)[0]
    seen.append(dict(k=k,p=pred,y=y,a=a,score=o[4]['score'],est=est,err=np.mean((pred[a]-y)**2),att=o[0].attention,rec=o[0].retrieved))
   trials.append(seen)
 return dict(n=n,trials=trials)
if __name__=='__main__':
 if 'freeze' in sys.argv:
  put('challengeX.json',dict(code=sha(root/'challengeX.py'),scope='Exploratory matched fresh single-step paired challenges, evaluator-only tags. 4 scenes per branch, independently restored offline.'))
 else:
  assert read('challengeX.json')['code']==sha(root/'challengeX.py')
  parent=origin();cfg=read('PROTOCOL_X.json')
  for n,s in zip(cfg['parents'],cfg['seeds']):
   control()
   if (Vdir/f'{n}.json').exists():readX(Vdir,n);continue
   writeX(Vdir,n,test(n,s,parent),[])

