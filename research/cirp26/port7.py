"""Additional read-only matched historical representation probe. Never fed back."""
from base7 import *
from core7 import batch7
def fields(x):
 # Generic action-indexed linear readout, same regularization and data
 return np.column_stack((np.ones(len(x)),x))
def train(x,y,acts,test):
 z=fields(x);h=fields(test);out=[]
 for a in range(5):
  mask=acts==a
  out.append(h@fit(z[mask],y[mask]))
 return np.stack(out,axis=1)
def run(n):
 with zipfile.ZipFile(root/f'raw6/pixels-{pid(n)}.zip') as z:bank=json.loads(z.read('at_birth.state.json'))['old_induction']
 x=np.array(bank['x']);y=np.array(bank['y']);acts=np.array(bank['act'])
 d=fetch('core',n)['A']['rows'];history=np.stack([np.r_[r['x'],r['core']] for r in d])
 joined=np.vstack((x[:,:18],history));a=np.r_[acts,[r['chosen'] for r in d]];target=np.vstack((y,[r['truth'][r['chosen']] for r in d]))
 mu=joined[:144].mean(0);sd=joined[:144].std(0);z=(joined-mu)/np.maximum(sd,.001)
 noise=np.random.default_rng([n,724]).permutation(len(z));trial=[]
 for size in [144,174]:
  parts={'raw':z[:,:10],'core':z[:,10:],'both':z,'shuffled':np.c_[z[:,:10],z[:,10:][noise]],'motor':z[:,:0]}
  pr={k:train(v[:size],target[:size],a[:size],v[-12:]) for k,v in parts.items()}
  trial.append(dict(size=size,p=pr,metrics={k:loss(p,np.array([r['truth'] for r in d[-12:]])) for k,p in pr.items()}))
 return trial
if __name__=='__main__':
 file='port_protocol7.json'
 if 'freeze' in sys.argv:freeze7(file,['port7.py','core7.py','core_protocol7.json'],dict(seeds=verify7('core_protocol7.json')['seeds'],type='descriptive diagnostic only; action-indexed common readout on 144 past and 174 past+new observations, 12 matched all-action held frames. No policy influence. Shuffled core negative control uses random permutation of inputs only.'))
 else:runset('port',verify7(file)['seeds'],run,file)

