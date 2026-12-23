from base6 import *
from practice6 import practice,transfer,identify
from states6 import preferences,state_trials
import sys
pilots=[130091,130092,130093]
formal=list(range(132000,132032))
def run(n,base):
 parent=parent4(pairid(n),base);save_parent(pairid(n),parent)
 m,tr=practice(n,parent)
 return dict(n=n,training=tr,transfer=transfer(n,m),agency=identify(n,m),preference=preferences(n,parent),regulation=state_trials(n,parent),llm=len(blocked))
if __name__=='__main__':
 g=lock6();base=parents()
 if '--sym' in sys.argv:
  result={}
  for n in formal:
   safe();result[n]=preferences(n,parent4(pairid(n),base))
  put('symmetry6.json',result);print('symmetry verified',len(result))
 else:
  for n in pilots if 'pilot' in sys.argv else verify('PROTOCOL_VI.json')['seeds']:
   safe();start=time.time()
   if (root/f'raw6/main-{n}.idx').exists():get('main',n);continue
   d=run(n,base);archive('main',n,d)
   print(n,len(d['training']['graph']['nodes']),d['transfer']['fresh']['curves']['full'],round(time.time()-start,2),flush=True)
