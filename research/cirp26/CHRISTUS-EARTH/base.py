from pathlib import Path
import os,sys,time,json,hashlib,shutil,ctypes,io,gzip,zipfile,copy
ROOT=Path(__file__).resolve().parent
parent=ROOT.parent
sys.path.insert(0,str(parent/'runtime-source'))
sys.path.append(str(Path.home()/'workspace/WPHR/.venv/Lib/site-packages'))
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='-1')
def offline(e,a):
 if e in ('socket.connect','socket.bind','socket.getaddrinfo','subprocess.Popen','os.system') or (e=='import' and a[0].split('.')[0] in ('llama_cpp','transformers','torch','christus_hybrid_local')):raise PermissionError(e)
sys.addaudithook(offline)
import numpy as np
from wphr.cognition.smctrn import SparseModularCTRN
DATA=ROOT/'data';DATA.mkdir(exist_ok=True)
assert __debug__
def digest(f):
 with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def dump(f,d):
 with open(f,'x',encoding='utf8') as b:json.dump(d,b,default=lambda v:v.tolist(),allow_nan=False,ensure_ascii=False,indent=1)
def guard():
 a=(ctypes.c_ulonglong*8)();a[0]=64
 assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(a))
 if min(a[2],a[4])<950*1024**2 or shutil.disk_usage(ROOT).free<7*1024**3:raise RuntimeError('reserve')
 if (ROOT/'STOP').exists():raise InterruptedError
def usage():
 m=(ctypes.c_size_t*12)();m[0]=ctypes.sizeof(m)
 assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(m),ctypes.sizeof(m))
 return round(m[2]/2**20,2)
def heritage():
 with np.load(DATA/'genesis.npz') as z:return {k:z[k] for k in z}
def template():
 spec=read(parent/'coreconfig13.json')
 return SparseModularCTRN(spec['cfg'],spec['seed'],dt=spec['dt'],module_order=tuple(spec['order']),finite_policy='raise')
if sys.platform=='win32':ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)

