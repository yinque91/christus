from clone4 import *
import math,time,sys
DST=Path('RESEARCH_ROOT/CHRISTUS_AMD01_20261221_evidence')
def verify4():
 for k,v in read4(ROOT4/'seal4.json')['files'].items():
  if sha4(ROOT4/k)!=v:raise ValueError(k)
def freeze():
 tail=lambda k,p:sum(math.comb(32,i)*p**i*(1-p)**(32-i) for i in range(k,33))
 k=next(i for i in range(17,33) if 2*tail(i,.5)<=.025)
 power=tail(k,.8)+tail(k,.2);assert power>=.8
 cfg=dict(title='CIRP11-IV / AMD01',time=time.time(),seeds=sorted(map(int,read4(ROOT4/'inheritance4.json')['sources'])),
  arms='ABCDEFGHI',training=77114,rounds=4,block=8,held=88295,test=[[1,'ABC',2],[2,'ABC',2],[3,'ABC',2]],
  primary='Final binary source Brier on all A+B held trials (24 per seed, both latent roles), A vs C selection and A vs D random generation with same validation. Two-sided exact signs ties dropped, .025 each and lower mean/majority required. No post hoc change. 32 seeds conditional on old histories.',
  power=dict(k=k,win=.8,power=power,assumption='32 independent branch pairs, large effect, tie free; no joint guarantee'),
  secondary='Brier by domain and unseen structure, proper class accuracy at .5 with ties half, 5-bin confidence calibration, C mean absolute deviation from .5 and wrong certainty >=.90. Compare first passive cue to after two selected probes, B informative selection relative to random without training on oracle, archived action-response retention with original 48 cases, uncertainty control F. Score all failures.',
  methods='A residual-guided symbolic composition. B fixed primitives, C selection restricted to primitives, D randomly sampled compositions, E no persistent composite at transfer, F A without identifiability/fit attenuation, G short memory only and M blocked, H frozen original prior, I prior Phase III per-event attribution and action scoring. All have identical three observations per episode, 24 train, 36 independent holdout, same maximum 3 synthesis rounds and 12 survivors per expansion. Shadow work for controls. Validation selects trees on unlabeled observed consequences.',
  novelty='Novel syntactic expression: at least two internal operations, absent from initial library. Distinct canonical trees counted once per seed. Functional screen: removing retained nonprimitive trees and reverting to original leaves when empty worsens A+B Brier; also require exact replay and lower A+B Brier than C and D to claim branch-level incremental support. Independent efficacy of an individual tree additionally requires its single deletion worsens A+B Brier on heldout. No claims of new primitive operators, unbounded creativity or MFSC.',
  multi='Same-input remove M/R/K/direct core columns one at a time; paired trajectory replays with blocked channels where practical. Track changes in selection, resource allocation, forecasts and structural learning. No reward, attribution labels or environment category visible to learner. Real Phase III matched pairs re-audited, all new data simulated.')
 write4(ROOT4/'protocol4.json',cfg)
 files=[*ROOT4.glob('*.py'),*(ROOT4/'runtime-source').rglob('*.py'),*(ROOT4/'christus_hybrid_local').glob('*.py'),ROOT4/'runtime-source/configs/default.json',ROOT4/'live/unified_subject.json',ROOT4/'live/long02.db',*(ROOT4/'live').rglob('*4549*.npz'),ROOT4/'inheritance4.json',ROOT4/'protocol4.json',ROOT4/'twins4.json',ROOT4/'heritage3.json']
 write4(ROOT4/'seal4.json',dict(time=time.time(),python=sys.version,files={p.relative_to(ROOT4).as_posix():sha4(p) for p in files}))
 print(sha4(ROOT4/'seal4.json'),power,k)
if __name__=='__main__':freeze()

