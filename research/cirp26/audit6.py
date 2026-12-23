from study import *
from init6 import root,d5,read,put
from restore4 import parent4,past
from formation import sight
from inquiry3 import sense
from causal5 import CausalSelfModel
from world2 import Bench,draw
from tendency5 import train
from collections import Counter
import methodspace5 as ms,ast
from methods4 import plan
ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x40)
def model(n):
 m=CausalSelfModel()
 for j in range(8):
  for i in [2,4,5,6,7]:
   b=Bench(n,j%4,5100+8*j+i);pair=b.sample()
   a=i-3 if i>=4 else 0
   y=sight(b.apply(a))[:2]-sight(pair[1])[:2]
   m.update(0,0,None if False else [0,0],y)
 return m
def run():
 base=parents();tw=[];probes=[];p0=[];leak=[];cuts=[]
 for row,r in zip(read('TENDENCY_V.json')['rows'],read('METHOD_SPACE_V.json')['rows']):
  check();n=row['seed'];p,s=parent4(n,base);m=model(n)
  with np.load(d5/f'causal5/{n}.zip') as z:p0.extend([float(z['p_'+str(j)]) for j in range(16)])
  with past(n,'agency3') as z:
   for a in json.loads(z.read('agency.json')):
    if a['case']!=1:continue
    cur=sense(np.array([a['pair']],np.uint8))[0,:2];y=sight(np.array(a['post'],np.uint8))[:2]-cur
    prob,h=m.infer(1,1,a['prior'],y)
    dist=np.linalg.norm(np.array(m.external)-y,axis=1)
    tw.append(dict(n=n,trial=a['trial'],motor=a['issued'],old=a['score'],prediction=a['prior'],observed=y,self_distance=np.linalg.norm(y-a['prior']),nearest=dist.min(),nearest_index=dist.argmin(),external=m.external[int(dist.argmin())],p=prob,raw=1/(1+np.exp(h['log_ext']-h['log_self'])),**h))
  x,y=ms.data(n,'test');tree=ast.literal_eval(r['arms']['A']['tree'])
  overlap=len(set(map(tuple,x))&set(map(tuple,np.vstack([ms.data(n,k)[0] for k in ('train','val')]))))
  leak.append([n,overlap,tree,float(np.mean((ms.evaluate(tree,x,{})-y)**2))])
  with zipfile.ZipFile(d5/'channels5'/read(d5/f'channels5/{n}.json')['file']) as z:
   f,k=[json.loads(z.read(c+'/stages.json'))[-1] for c in ('full','K')]
   def as_tuple(t):return t if isinstance(t,int) else tuple(map(as_tuple,t))
   vf,vk=[json.loads(z.read(c+'/predictions.json')) for c in ('full','K')]
   # hold proposals, sensory history and bank constant; mask only K at test
   for j,(u,v) in enumerate(zip(vf,vk)):
    x=np.array(u['inputs']);x[:,9]=0
    actual={0:np.array(u['y0']),**{a[0]:np.array(a[-1]) for a in u['steps']}}
    alt=plan(list(map(as_tuple,f)),x,actual,'A',None,[])
    cuts.append([n,j,u['evidence'][-1]['p'],alt['posterior'],v['evidence'][-1]['p'],f==k,u['evidence'][-1]['separation'],alt['separation']])
  for key,pref in [('prefer1',3),('prefer2',4)]:
   q=copy.deepcopy(p)
   for stage,bid,dom in [('formation',8000,0),('maintenance',8600,0),('reversal',9100,0),('transfer',9200,1)]:
    if bid==8000:train(q,n,7000,pref)
    if bid==8600:
     for j in range(6):q.observe(Bench(n,0,8500+j).sample(),False)
    if bid==9100:train(q,n,9000,7-pref)
    for j in range(6):
     _,_,_,opts,h,w,sup=q.observe(Bench(n,dom,bid+j).sample(),True)
     assert w==row[key][stage][j] and len(opts)==5
     probes.append([n,pref,bid+j,w,h['score'],h['spread'],sup,np.bincount(q.bank.act,minlength=5)])
 print(len(tw),np.mean([a['p'] for a in tw]),sum(a['support_overlap'] for a in tw),[a for a in tw if a['p']!=.5])
 put('audit6.json',dict(twins=tw,probes=probes,e01=p0,leak=leak,cuts=cuts,archive_pairs=len(base[2]),llm=len(blocked)))
if __name__=='__main__':run()
