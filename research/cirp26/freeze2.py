from inherit import *
from math import comb
import time,sys
def xs(p):return json.loads(p.read_bytes())
def dump(name,data):
 with (R/name).open('x',encoding='utf8') as f:json.dump(data,f,indent=1,ensure_ascii=False)
def seal():
 n=32
 prob=lambda j,p:sum(comb(n,i)*p**i*(1-p)**(n-i) for i in range(j,n+1))
 k=next(i for i in range(17,n+1) if 2*prob(i,.5)<=.05/8)
 dump('design2.json',dict(name='CKF-01 / paired intervention v1',created=time.time(),seeds=list(range(96021,96053)),steps=48,at=[12,48],arms='ABCDEFG',probes=6,
   controls=dict(A='autonomous hypothesis disagreement and uncertainty, inherited tie break',B='same input trajectory, action hidden',C='uniform random practice',D='frozen learning with shadow state',E='no M + last 8 transitions, posterior summary retained',F='outcome history rolled by one, causal feedback still observed',G='wrong motor label at credit assignment',H='hold displacement zero',I='empirical per-action mean, A observations'),
   sequence='One continuous cognitive history over 48 independent two-frame perceptual contexts followed by single interventions. One action per episode. No forced target. Fresh exogenous draws shared across arms. H/I computed from A without extra inputs. Fixed 5 candidates. Every intervention probe compares exact twins incl. no-op; never admit counterfactual outcomes to training.',
   primary='per seed RMS Euclidean error of predicted action-minus-noop displacement vs true paired effect; equal mean of squared errors over 3 unseen families x 6 probes x 4 interventions at step 48 then sqrt. Two-sided exact sign tests A minus each B-I, ties excluded, .05/8. Require negative mean difference, majority of paired wins and corrected significance. No seeds removed. Separate claim of active advantage requires C. No retroactive metric changes.',
   power=dict(k=k,p80=prob(k,.8)+prob(k,.2),assumption='32 independent environment seeds conditional on a single parent, tie-free .8 win probability; not joint power'),
   secondary='Frozen tests at 12 and 48 on identical probes. Reduction in primary loss from 12 to 48 for A vs C measures information acquisition benefit. Absolute moving error, exogenous displacement error, positive direction dot fraction, cause dominance classification (effect norm greater than background motion norm), same-family error, sensitivity to distractor-only twin per effect, historical first eight screen MAE, hidden archive/credit ablations, per-arm training CPU, top-model worse than mixture as counterexample, next choice with/without accumulated evidence. Descriptive only.',
   interpretation='Support limited transferable action knowledge only if A beats B D F G H I and beats hold in each family with lower mean at 48 than 12, independently recomputed. E additionally required for long archive benefit. Preference, open creativity, real agency and MFSC not implied. All outcomes retained. No live subject change.'))
 files=[*R.glob('*.py'),*(R/'runtime-source').rglob('*.py'),*(R/'christus_hybrid_local').glob('*.py'),R/'design2.json',R/'root_evidence.json',R/'live/unified_subject.json',R/'live/long02.db',R/'runtime-source/configs/default.json',R/xs(R/'parent.json')['model']['path'],*(R/'live').rglob('*4549*.npz')]
 dump('seal2.json',dict(time=time.time(),version=sys.version,files={f.relative_to(R).as_posix():hashfile(f) for f in files}))
 print(hashfile(R/'seal2.json'),k,xs(R/'design2.json')['power'])
def verify():
 for k,h in xs(R/'seal2.json')['files'].items():
  if hashfile(R/k)!=h:raise ValueError(k)
if __name__=='__main__':seal()

