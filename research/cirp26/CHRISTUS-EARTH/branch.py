"""Continue a sealed world into an independent session."""
from earth import *
from local import sessions,lock,guard,read,dump,digest,execute,DATA,time
if __name__=='__main__':
 lk=lock();guard()
 root=DATA/'colony' if '--formal' in sys.argv else DATA/'innovation/live'
 src=read(root/'latest.json');path=root/src['path']
 assert path.parent==root and digest(path)==src['sha']
 h=(Session if root.name=='colony' else Updated).restore(path)
 assert h.w.tick==1120
 folder=sessions/str(time.time_ns());folder.mkdir(parents=True)
 dump(folder/'from.json',dict(source=str(path),**src))
 (folder/'delay').write_text('.04');(sessions/'current').write_text(folder.name)
 print(folder,h.w.tick)
 execute(h,folder,h.w.tick+(8 if '--test' in sys.argv else 512),True,chunk=16)
 print('Saved',h.w.tick)
