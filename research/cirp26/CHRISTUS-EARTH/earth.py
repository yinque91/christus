"""Versioned session checkpoints. Existing local.py remains sealed."""
import local,sys
from innovation import Innovation
from habitat import Habitat
class Session(Habitat):
 def __init__(self,*a,variant='formal',**kw):
  super().__init__(*a,**kw)
  if variant=='innovation':
   assert self.d.mode=='both'
   self.d.__class__=Innovation
  else:assert variant=='formal'
  self.args['variant']=variant
class Updated(Session):
 def __init__(self,*a,**kw):
  kw.setdefault('variant','innovation')
  super().__init__(*a,**kw)
if __name__=='__main__':
 local.Habitat=Session
 if sys.argv[1:2]==['develop']:
  sys.argv[1]='start';local.Habitat=Updated
 local.main()
