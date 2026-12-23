import sys,os
blocked=[]
def forbid(*args,**kw):
 blocked.append('denied')
 raise PermissionError('offline numeric study')
def guard(event,args):
 if event in ('subprocess.Popen','os.system','socket.connect','socket.getaddrinfo','socket.sendto','socket.bind') or event=='import' and args[0].split('.')[0] in ('llama_cpp','torch','transformers','onnxruntime'):forbid()
sys.addaudithook(guard)
from mechanisms import *
from christus_hybrid_local.engine import LocalCognitiveEngine
for name in ('start','complete','complete_meta','complete_json','stream','__init__'):setattr(LocalCognitiveEngine,name,forbid)
import io,zipfile,shutil,ctypes,msvcrt,traceback
from fork import write
from reserve11 import mem
def encode(obj):
 return json.dumps(obj,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist(),separators=(',',':')).encode()
def snapshot(z,key,b,c):
 arrays={'core_'+k:v for k,v in c.state_arrays().items()}
 for k,o in vars(b).items():
  if hasattr(o,'__dict__'):arrays.update({k+'.'+n:a for n,a in vars(o).items()})
  else:arrays[k]=o
 f=io.BytesIO();np.savez(f,**arrays);z.writestr(key+'.npz',f.getvalue())
def parents():
 from runtime10 import restore,resume
 s=restore()
 try:
  b=resume(s);b.__class__=Lab
  return b,copy.deepcopy(s.runtime.adapter.subject.core),list(archive_pairs())
 finally:s.runtime.adapter.close()
def mae(x,y):return float(abs(x-y).mean())
def battery(b,seed,rows):
 out=[]
 for uid,pic,a,q,_ in rows[:8]:
  p,_,m=trial(b,pic,a)
  out.append(dict(domain=-1,id=uid,known=mae(p,tiles(q)),pred=p,target=tiles(q),token=m.symbol))
 for kind in range(4):
  g=Scene(seed+500000,kind)
  for j in range(4):
   pic=g.frame()/255.;a=targets(pic)[1+j]
   p,h,m=trial(b,pic,a)
   q=g.step(a);y=tiles(q/255.)
   out.append(dict(domain=kind,t=j,action=a,known=mae(p,y),hidden=mae(h,y),hold=mae(tiles(pic),y),pred=p,marginal=h,target=y,token=m.symbol))
 return out
def probes(b,r,seed,swap):
 out={}
 for kind in (1,2,3):
  pic=Scene(seed+500000,kind).frame()/255.;opts=targets(pic);store={}
  for key in ['full','attention','retrieval','swap','permutation','lag','noC','noK','noM','noR','noPosterior']:
   x=copy.deepcopy(b)
   if key.startswith('no') and len(key)==3:x.off=(dict(C=C,K=K,M=M,R=R)[key[-1]],)
   if key=='permutation':
    gen=np.random.default_rng(seed+kind)
    for v in [x.reg.fast,x.reg.mid,x.reg.long,x.reg.innovation,x.net.z[R]]:gen.shuffle(v)
   _,_,m=trial(x,pic,opts[1],lag=key=='lag',cut=key,swap=swap if key=='swap' else None)
   d=r.choose(m,pic,opts,key!='noPosterior');ix=d['index']
   g=Scene(seed+500000,kind);after=g.step(opts[ix])/255.
   store[key]=dict(ix=ix,action=opts[ix],prediction=d['preds'][1],scores=d['scores'],retrieval=m.retrieved,
              loss=mae(d['preds'][ix],tiles(after)),attention=m.attention,token=m.symbol,after=tiles(after),displacement=g.v)
  out[str(kind)]=store
 return out
def runseed(seed,z,base,core,rows,steps):
 reference=[];summ={};swap=Lab.restore(P/rows[8][4])
 # Replay only a historical transfer with a matched sensory precursor.
 replay=[]
 for uid,p,a,q,_ in rows[8:8+steps]:
  _,_,m=trial(base,p,a);replay.append((uid,m.feature(a),tiles(q)-tiles(p)))
 for arm in 'ABCDEFUGJT':
  start=time.process_time();b=copy.deepcopy(base);c=copy.deepcopy(core);g=Scene(seed,0)
  r=Rival([] if arm=='F' else rows[8:]);rng=np.random.default_rng(seed)
  if arm=='F':b.off=(M,)
  b.blind=arm=='B'
  events=[];initial=b.params()
  snapshot(z,arm+'0',b,c)
  for t in range(steps):
   uid=f'{seed}/{arm}/{t}';frame=g.frame();pic=frame/255.;opts=targets(pic)
   before=b.params();pos=g.p.copy();vel=g.v.copy()
   b.prepare(pic,learn=arm!='E',lag=arm in 'DG')
   d=r.choose(b,pic,opts,arm!='U');rand=int(rng.integers(len(opts)))
   ix=d['index']
   if arm in 'BEJT':
    assert np.array_equal(reference[t][0],frame)
    ix=reference[t][1]
   if arm=='C':ix=rand
   if arm=='D':ix=d['variance']
   if arm=='A':reference.append((frame,ix))
   a=opts[ix];pred=d['preds'][ix]
   h=dict(uid=uid,frame=frame,position=pos,velocity=vel,options=opts,chosen=ix,action=a,policy=d,history=list(r.ids),before=before,
          attention=b.attention,retrieval=b.retrieved,sender=b.sender,wire=b.net.wire,precision=b.net.att,latent=b.net.z.copy(),reg=b.reg.project(),token=b.symbol,llm=len(blocked))
   z.writestr(uid+'.before.json',encode(h))
   after=g.step(a);q=after/255.;effort=float(np.linalg.norm(g.p-pos))
   u=copy.deepcopy(b) if arm=='E' else b
   u.learn(a,q,1.,0. if arm=='B' else effort)
   if arm=='B':u.body*=0
   if arm=='E':
    for k in ['error','pred','body','cycle','cost','effort']:setattr(b,k,getattr(u,k))
   corestep(c,b)
   rr=copy.deepcopy(r) if arm=='E' else r
   rev=rr.update(d,pic,opts,ix,q,uid) if arm!='B' else []
   # Equal opportunity for one shadow replay per update. Never touch retention probes.
   rid,x,y=replay[t];alt=copy.deepcopy(b.world)
   alt.update(x,y)
   forgetting=mae(b.world.predict(x),y)-mae(base.world.predict(x),y)
   kept=(arm=='J' or (arm=='T' and forgetting>0))
   if kept:b.world=alt
   if arm=='E':assert initial==b.params()
   snapshot(z,arm+str(t+1),b,c)
   result=dict(uid=uid,frame=after,actual=tiles(q),position=g.p,velocity=g.v,loss=mae(pred,tiles(q)),effort=effort,revision=rev,
     after=b.params(),replay=rid,kept=kept,old_drift=forgetting,reg=b.reg.project(),belief=r.w,core_step=c.step_index)
   z.writestr(uid+'.after.json',encode(result))
   events.append(dict(ix=ix,action=a,loss=result['loss'],kept=kept,delta=effort,conflicts=sum(x['context_loss']>x['pooled_loss'] for x in rev),revisions=len(rev),token=b.symbol,top=d['index'],options=len(opts)))
  cpu=time.process_time()-start
  tests=battery(b,seed,rows)
  prior=probes(b,r,seed,swap) if arm in 'AC' else {}
  summ[arm]=dict(events=events,tests=tests,probes=prior,cpu=cpu,params=b.params(),initial=initial)
 return summ
def check():
 if (ROOT/'STOP').exists():raise SystemExit('STOP')
 if shutil.disk_usage(ROOT).free<7*1024**3 or min(mem())<900*1024**2:raise SystemExit('resource guard')
def execute(smoke=False):
 assert __debug__
 root=ROOT/('preflight' if smoke else 'formal')
 root.mkdir(exist_ok=True)
 guardfile=(ROOT/'study.lock').open('a+b');msvcrt.locking(guardfile.fileno(),msvcrt.LK_NBLCK,1)
 ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
 if not smoke:
  from register import verify
  verify()
 config=read(ROOT/'protocol.json') if not smoke else dict(seeds=[73],steps=2)
 base,core,rows=parents()
 for seed in config['seeds']:
  check()
  while (ROOT/'PAUSE').exists():check();time.sleep(2)
  tag=root/f'{seed}.json'
  if tag.is_file():
   row=read(tag)
   assert sha(root/row['file'])==row['sha256']
   continue
  if sum(p.stat().st_size for p in root.iterdir())>1400*1024**2:raise SystemExit('size guard')
  p=root/f'{seed}-{time.time_ns()}.zip';t=time.time()
  try:
   with zipfile.ZipFile(p,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    summary=runseed(seed,z,base,core,rows,config['steps'])
    assert not blocked
    z.writestr('summary.json',encode(summary))
   row=dict(seed=seed,file=p.name,sha256=sha(p),bytes=p.stat().st_size,started=t,seconds=time.time()-t,ram_commit=mem(),llm=len(blocked),seal=sha(ROOT/'seal.json') if not smoke else None)
   write(tag,row);print(seed,row['bytes'],round(row['seconds'],2),flush=True)
  except Exception:
   p.with_suffix('.error').write_text(traceback.format_exc(),'utf8');raise
if __name__=='__main__':execute('--smoke' in sys.argv)



