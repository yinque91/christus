from clone3 import *
from math import comb
import time,sys
def write3(k,obj):
 with (R/k).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=1)
def validate():
 for k,h in read3(R/'seal3.json')['inputs'].items():
  if digest3(R/k)!=h:raise ValueError(k)
def main():
 n=32
 tail=lambda k,p:sum(comb(n,i)*p**i*(1-p)**(n-i) for i in range(k,n+1))
 k=next(i for i in range(17,n+1) if 2*tail(i,.5)<=.025)
 power=tail(k,.8)+tail(k,.2)
 assert power>=.8
 design=dict(created=time.time(),id='CIRP11 Phase III ECI01',seeds=sorted(map(int,read3(R/'heritage3.json')['seeds'])),steps=16,probes=12,slate=4,arms='ABCDEFGHI',kinds='ABCDEFUS',
 power=dict(threshold=k,at_win80=power,assumption='32 inherited branches conditional on common parent; no ties; powered for large effects, no optional extension'),
 primary='A vs B and A vs F only. Seed metric sqrt(mean squared Euclidean error of action-minus-idle effect over A..F x 3 novel shapes x 12 contexts x 4 commands)). Equal 16 chances, four arrays of 5 possible actions each, cost per action 1 to 1.5, common budget 24. Two sided sign tests removing exact ties, Bonferroni .025. Require lower mean and win majority on both. U and S separate negative controls.',
 controls='A full; B random; C same evidence incl motor with no choice; D direct error policy updating old rule reliability; E one old partition no alternatives, chooses low count/cost; F same ensemble, low count/cost without seeking contradictions; G no M or old transition estimates, reconstruct centers with current evidence, low count/cost; H frozen on A; I action means on A. Shadow computations retained, record CPU.',
 secondary='On common held out distribution, measure directional contradiction against frozen template (negative dot), detection recall and specificity; corrected when dev error below step-0 for two consecutive checkpoints (17 censored, affected seeds only if dev initial RMS >2.5); dev gain in squared error at last complete interaction below equal energy 16 and per cost; direction reliability by max class posterior vs positive dot, Brier and 5-bin ECE for A B C D E F H. U directional confidence and overconfidence (>=.90). Knowledge change requires better unseen outcomes, not just choice. Diagnostic trace of candidate challenges where old directional rule locally contradicted, cumulative posterior turnover and same-state choice vs count.',
 c2='Independent new exogenous draws for the inherited 32 A48 starts using Phase II adaptive wind and reversal, 48 training and 28 probe contexts. Reproduction criterion mean balanced accuracy within .05 of .91207 and >.8. Additional five agency cases with matched external displacement and no outcome labels. No claims about MFSC based on this alone. All outcomes retained.',
 decision='Joint evidence for superior autonomous inquiry requires both primary advantages, improvement in diagnostic identification, stable negative control, no high-confidence overreach in U. Predefined hypothesis language is not evidence of its invention.')
 write3('design3.json',design)
 paths=[*R.glob('*.py'),*(R/'runtime-source').rglob('*.py'),*(R/'christus_hybrid_local').glob('*.py'),R/'runtime-source/configs/default.json',R/'live/unified_subject.json',R/'live/long02.db',*(R/'live').rglob('*4549*.npz'),R/'heritage3.json',R/'design3.json',R/'seal2.json',R/read3(R/'parent.json')['model']['path']]
 write3('seal3.json',dict(time=time.time(),version=sys.version,inputs={p.relative_to(R).as_posix():digest3(p) for p in paths}))
 print(k,power,digest3(R/'seal3.json'))
if __name__=='__main__':main()

