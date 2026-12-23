"""Independent evaluator. Motor index and preview pixels only; no state indicators sent."""
import numpy as np
from world2 import draw,Bench
def build(seed,kind,layout,trial,role,split):
 # Counterfactual histories share every exogenous variable across both causes.
 g=np.random.default_rng([seed,ord(kind),layout,trial,split,2319])
 table=Bench(seed,0,711).table
 tone=int(g.choice([142,224]));bg=int(g.choice([12,34]))
 orient=1 if tone>180 else -1
 shape=[0,1,2,3][layout]
 radius=int(g.integers(4,7));center=np.array([48,30])
 cmd0=int(g.integers(1,5))
 allcmd=np.r_[cmd0,np.tile(np.arange(5),2)]
 phase=np.r_[0,np.repeat([0,1],5)]
 # Latent external source follows the motor on some/all available interventions.
 mask=np.ones(11,bool)
 if kind=='A':mask[:]=False
 if kind=='B':mask[g.choice(np.arange(1,11),2,replace=False)]=False
 if layout==2 and kind=='B':
  mask[:]=True;mask[6+g.integers(5)]=False
 # Velocity, source cues and rendered outcome have independent coordinate origins.
 sources=[];frames=[];out=[];truth=[]
 for j,cmd in enumerate(allcmd):
  now=center+g.integers([-15,-9],[16,10]);q=center+g.integers([-15,-9],[16,10])
  drift=g.integers(-3,4,2)
  if layout==1:drift[1]+=int(np.sign(now[0]-48))*2
  if layout==2:drift[0]+=int(phase[j])*2-1
  eff=orient*table[cmd].astype(int)
  free=eff.copy() if mask[j] else np.roll(eff,1)*[1,-1]
  if not mask[j] and not np.any(free):free=g.choice([-4,4],2)
  if layout==3 and not mask[j]:
   free=(free+np.sign(drift)*2).astype(int)
  cue=free.copy()
  # Third holdout has an additional external cause with no perfect preview.
  if layout==3 and not mask[j]:free=free+g.integers(-2,3,2)
  dest=now+drift+(eff if role else free)
  image=lambda pt:draw(pt,shape,radius,tone,bg)
  frames.append([image(now-drift),image(now)])
  sources.append([draw(q-cue,shape,4,192,16),draw(q,shape,4,192,16)])
  out.append(image(dest))
  truth.append(np.r_[eff,free,drift,mask[j]])
 return (np.array(frames),np.array(sources),allcmd,phase),np.array(out),np.array(truth)

