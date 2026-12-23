from analysis4 import *
def main():
 verify4();d=DEST/'transfer4';rows=[]
 ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x40)
 if not (DEST/'confirm4_plan.json').exists():write4(DEST/'confirm4_plan.json',dict(time=time.time(),script=sha4(Path(__file__)),scope='Secondary replication of seven novel single-deletion improvements, unchanged online_old forest and fresh stimuli. Direction only, no selection or tuning. Positive if removing same tree increases Brier on A+B.'))
 assert read4(DEST/'confirm4_plan.json')['script']==sha4(Path(__file__))
 mapping=read4(DEST/'independent4.json')['programs'];deadline=time.time()+900
 for a in read4(DEST/'novelty4.json')['rows']:
  if not a['novel']:continue
  n=a['seed'];f=d/f'{n}.json'
  while not f.exists():
   gate4(d)
   if time.time()>deadline:raise TimeoutError()
   time.sleep(3)
  info=read4(f);assert sha4(d/info['file'])==info['sha']
  with zipfile.ZipFile(d/info['file']) as z:
   with np.load(BytesIO(z.read('online/inputs.npz'))) as q:x=q['features']
   with np.load(BytesIO(z.read('held/raw.npz'))) as q:
    images=q['images'];post=q['outcomes']
   truth=loadz(z,'held/oracle');terms=forest(info['bank']['online_old'])
   assert terms==forest(a['bank'])
   measured=np.stack([[sight(r)[:2]-sight(p[1])[:2] for r,p in zip(rs,ps)] for rs,ps in zip(post,images)])
   def loss(t):
    return mean((counter(t,dict(inputs=h,y0=y[0]),y)[0]-v['role'])**2 for h,y,v in zip(x,measured,truth) if v['kind']!='C')
   full=loss(terms);assert abs(full-info['scores']['online_old']['AB']['Brier'])<1.e-9
   for j,t in enumerate(a['bank']):
    if mapping[str(t)]['signature'] not in a['novel']:continue
    other=loss(terms[:j]+terms[j+1:] or list(range(10)))
    rows.append(dict(seed=n,tree=t,original=a['single'][str(t)],fresh=other-full,full=full,deleted=other,reproduced=other-full>1.e-10))
 print(len(rows),sum(x['reproduced'] for x in rows))
 write4(DEST/'confirmed4.json',rows)
if __name__=='__main__':main()

