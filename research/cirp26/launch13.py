from run13 import *
from readonly13 import *
if __name__=='__main__':
 assert __debug__
 lock=(root/'phase13.lock').open('a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1);cfg=read('PROTOCOL_XIII.json');coreGuard()
 for f,h in cfg['code'].items():assert sha(root/f)==h
 n=int(sys.argv[1]) if len(sys.argv)>1 else cfg['parents'][0]
 i=int(sys.argv[2]) if len(sys.argv)>2 else 0
 assert n in cfg['parents'] and 0<=i<3
 data=readonly(n,i)
 a,y=roll(data,Port(data),cfg['slots'],'A',0)
 assert json.loads(encode(a))==load13('rest',n)['logs'][i]['A']
 print('CIRP20 | offline replay |',n,i,'| 5061 ->',a['step'])
 print('Slot  Operation  Address  Pending contrast')
 for t,e in enumerate(a['events']):
  if t==0 or e[:3]!=a['events'][t-1][:3]:print(t,*e[:3])
 print('Exact event and state match | no external action executed')
 print(Counter(e[0] for e in a['events']))

