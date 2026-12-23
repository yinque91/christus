from fork import *
import math,time
def tail(n,k,p=.5):return sum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(k,n+1))
def inventory():
 paths=[R/f for f in ('study.py','register.py','mechanisms.py','arena.py','protocol.json','parent.json','live/unified_subject.json','live/long02.db','runtime-source/configs/default.json','manifest_audit.json','audit.json')]
 paths+=[*R.glob('*.py'),*(R/'runtime-source').rglob('*.py'),*(R/'christus_hybrid_local').glob('*.py'),*(R/'live').rglob('*4549*.npz'),R/read(R/'parent.json')['model']['path']]
 folder=P/'runs'/read(P/'monitor.json')['run']
 paths+=[folder/'events.jsonl',*(folder.glob('*.png')),*(folder.glob('*.before.npz'))]
 return {str(f.relative_to(V)):sha(f) for f in paths}
def verify():
 s=read(R/'seal.json')
 for key,h in s['files'].items():
  if sha(V/key)!=h:raise ValueError(key)
def register():
 n=32;k=next(i for i in range(n+1) if 2*tail(n,i)<=.05/5)
 write(R/'protocol.json',dict(study='CIRP11 / MFSC11 v1 numeric limited validation, offline only',created=time.time(),seeds=list(range(71101,71133)),steps=8,
  arms=dict(A='partition disagreement x attention',B='identical A trajectory, no efference copy or action history update',C='uniform options',D='CIRP10 original variance and previous message',E='A trajectory frozen learned weights, dynamic state',F='no accessible M or archived rival examples; retain pretrained parameters',G='A lagged',U='A no posterior carry',J='A trajectory plus replay',T='A trajectory plus replay only on degraded old transition'),
  primary='per seed mean next-frame 40 tile MAE known action, equal weight domains 1,2,3, first four transitions each. A lower than B C D E F; two-sided exact sign tests, ties dropped, Bonferroni .01 per test; superiority needs all five with negative means and majority. No optional stopping.',
  power=dict(n=n,threshold=k,assumed_win=.80,per_contrast=tail(n,k,.80)+tail(n,k,.20),note='independent seed pairs conditional on one shared parent; no joint power guarantee'),
  secondary='descriptive only: hidden action uniform mixture, hold, domain 0, historical 1:8 retention (already seen by parent), per-tick gain (E minus arm)/8, MAE per domain, G/U versus A. J/T retention and transfer versus A/E. Time is not a matched resource. A and C counterfactual choices, prediction shift and attention, retrieval, regulation swap from archived event 9, permutation and single cuts, noPosterior. Context Brier worse than pooled marks conflict. Next differing A/U choice after conflict is not proof of causation. Count exact index changes on identical screens.',
  limits='No live extrapolation. Eight opportunities each, same predictor, frozen evaluation. Blind passive trajectory. Simulation ticks not wall time. No new goals induced. Exclude no seeds. Incomplete seed retained and restarted as new archive, never rerun a complete one. Abort if integrity or LLM guard fails. No relabelling or endpoint substitution.'))
 write(R/'seal.json',dict(time=time.time(),python=sys.version,files=inventory()))
 print(k,read(R/'protocol.json')['power'],sha(R/'seal.json'))
if __name__=='__main__':register()

