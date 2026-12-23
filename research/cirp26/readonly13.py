from run13 import *
from types import SimpleNamespace
from wphr.cognition.smctrn import SparseModularCTRN
import zipfile,io
def readonly(n,i):
 cfg=read('coreconfig13.json')
 c=SparseModularCTRN(cfg['cfg'],cfg['seed'],dt=cfg['dt'],module_order=tuple(cfg['order']))
 w=load12('wake',n)['trials'][i]['live']['active']
 with zipfile.ZipFile(DX/f'end-{n}-{i}.zip') as z:
  with np.load(io.BytesIO(z.read('p.npz'))) as h:c.load_state_arrays({k[5:]:h[k] for k in h if k.startswith('core_')})
  bank=json.loads(z.read('bank'))
 u,l=hist(get11(n)['branches'][i])
 return (SimpleNamespace(c=c),None,restoreRouter(w['router']),np.vstack([u,vec(w['rows'],'u')]),np.vstack([l,vec(w['rows'],'loss')]),np.asarray(bank['x'])[-244:,10:18],np.asarray(bank['act'][-244:]))

