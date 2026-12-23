from habitat import *
def bench(n,N):
 guard();ids=np.arange(n)%96;h=Habitat(ids,6200+n)
 t=time.perf_counter();cpu=time.process_time();frames=[];w=ram=0
 for j in range(N):
  if j%8==0:guard()
  f=h.step();w+=f['physics'];frames.append(f);ram=max(ram,usage())
 elapsed=time.perf_counter()-t;compute=time.process_time()-cpu
 assert np.isfinite(h.d.core.h).all() and abs(h.d.core.weights).max()<=.35
 t=time.perf_counter();path=DATA/f'bench{n}.npz';store(path,frames);log=time.perf_counter()-t
 rec=dict(n=n,N=N,seed=6200+n,cpu_one=100*compute/elapsed,cpu_host=100*compute/elapsed/os.cpu_count(),ms=elapsed*1000/N,updates=n*N/elapsed,physics=1000*w/N,ram=max(ram,usage()),log=log*1000/N,bytes=path.stat().st_size,error=abs(h.w.residual()).max())
 dump(DATA/f'bench{n}.json',rec);print(n,rec['ms'],rec['ram'],flush=True)
if __name__=='__main__':
 if 'large' in sys.argv:
  assert (DATA/'stage9.json').exists()
  for n in (256,512,1024):bench(n,24)
 else:
  assert read(DATA/'stage6.json')['restore']
  for n in (16,32,64,128):bench(n,48)
  dump(DATA/'stage7.json',dict(n=128,ok=True))
