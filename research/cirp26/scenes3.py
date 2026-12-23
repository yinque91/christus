"""Evaluator only. The learner receives arrays, motor alternatives and their costs."""
import numpy as np
from world2 import draw,Bench
def make(seed,kind,stream,n,shape=0):
 g=np.random.default_rng([seed,773,ord(kind),stream,shape])
 table=Bench(seed,0,5).table
 frames=[];effects=[];latent=[];energy=[];renders=[];noise=[]
 for _ in range(n):
  x,y=g.integers([19,15],[77,45]);p=np.array([x,y]);v=g.integers(-3,4,2)
  light,large,aux,hidden=g.integers(0,2,4)
  # Correlation in most of the available contexts, but no selection script.
  if not shape and g.random()<.78:large=int(light)
  if not shape and g.random()<.75:aux=int(large)
  r=7 if large else 4
  if kind=='A':mode=large
  if kind=='B':mode=1-light
  if kind=='C':mode=1-large
  if kind=='D':mode=light ^ int(x>48)
  if kind=='E':mode=large ^ int(v[1]>0)
  if kind=='F':mode=light ^ int(g.random()<.23)
  if kind=='U':mode=hidden
  if kind=='S':mode=light
  tone=int(g.integers(127,155)+light*85);bg=int(g.integers(8,15)+aux*25)
  args=(shape,r,tone,bg)
  drift=v+np.rint(g.normal(0,.42,2))
  e=table*(2*mode-1)
  frames.append([draw(p-v,*args),draw(p,*args)])
  effects.append(e);latent.append([light,large,aux,mode]);renders.append((p+drift,args))
  energy.append(1+g.random(5)*.5);noise.append(drift)
 return np.array(frames),np.array(energy),np.array(effects),np.array(latent),renders,np.array(noise)
def result(scene,i,a):
 q,args=scene[4][i]
 return draw(q+scene[2][i,a],*args)

