from base7 import *
from revision7.revise import test15,test19,metric15,metric19,probe,evaluate,Rival
from revision7.inquiry import inadequacy,run17,metric16,metric17
from revision7.units import all7,metric18
from core7 import metric14
pilots=[140009,140010,140011]
seeds=list(range(142016,142048))
def blind(n,m):
 # No cause/colour labels or pair indicators passed to the learner.
 examples=get('appearance',pid(n))
 flat=[(x,y) for e in examples for x,y in zip(e['x'],e['y'])]
 order=np.random.default_rng([n,957]).permutation(len(flat));actor=Rival(m);logs=[]
 for i in order:
  x,y=map(np.asarray,flat[i]);a=int(x[10:15].argmax());h=options(x[:10],int(x[15:].argmax()))
  d=actor.candidates(m.predict(h),h);actor.feedback(d,a,y,str(i))
  logs.append(dict(i=i,p=d['result'][a],w=d['w'],y=y))
 return dict(log=logs,state=actor.snapshot(),tests={k:evaluate(actor,probe(n,k,m,998)) for k in ['A','C','D']})
def run(n):
 m=old(n)
 return dict(E15=test15(n,m),E16=inadequacy(n,m),E17=run17(n),E18=all7(n,m,n in pilots),E19=test19(n,m),replay=blind(n,m))
def scores(d):
 return dict(E15=metric15(d['E15']),E16=metric16(d['E16']),E17=metric17(d['E17']),E18=metric18(d['E18']),E19=metric19(d['E19']),replay={k:v['mse'] for k,v in d['replay']['tests'].items()})
def contrasts(s):
 a,b,c,d,e=[s['E'+str(i)] for i in range(15,20)]
 return dict(E15=a['frozen']['shift']['hidden']-a['full']['shift']['hidden'],E16=b['1']['old']['brier']-b['1']['full']['brier'],E17=c['full']['bits']-c['count']['bits'],E18=d['cases']['C']['network']-d['cases']['C']['full'],E19=e['linear']['final']-e['full']['final'])
if __name__=='__main__':
 file='PROTOCOL_VII.json'
 if 'pilot' in sys.argv:runset('study',pilots,run)
 elif 'freeze' in sys.argv:
  deltas=[contrasts(scores(fetch('study',n))) for n in pilots]
  power={}
  for k in deltas[0]:
   vals=np.array([q[k] for q in deltas])
   power[k]=dict(values=vals,sd=vals.std(ddof=1),approxN=int(np.ceil((3.42*vals.std(ddof=1)/max(abs(vals.mean()),1e-9))**2)))
  print(power)
  paths=['run7.py','init6.py','core_protocol7.json','core7.py','base6.py','formation.py','units6.py','challenge6.py','world2.py','practice6.py','inquiry3.py','study.py']+[p.as_posix() for p in Path('revision7').glob('*.py')]
  freeze7(file,paths,dict(seeds=seeds,calibration=power,previous=verify7('core_protocol7.json'),decision='32 unique restored branches, limited power for pilot small effects. No increasing N via pseudoreplication. Each seed is an entire blocked trajectory.',primary='E14 C-A held MSE; E15 frozen minus full hidden MSE after B-H; E16 absent-class old minus calibrated Brier; E17 full minus count bits per primitive; E18 network minus full C MSE; E19 online linear minus full final B MSE. Require positive mean and exact sign p<=.05/6. Secondary exploratory only.',E15='48 steps per A-H; 5 choices. blind prior archive replay separate. recovery two consecutive six-trial blocks MSE<4 (evaluated only); 49 censored. old <=110% frozen. Z withheld from pilot. Action-conditioned 20 numeric partitions, fitted head and online residual pairing. 8 conditions.',E16='48 trials x 4 contexts; missing reliability posterior competing with two old predictors. diagnostic flag>.5 for metric only. ROC last 24 opposite vs preserved. uncertainty judged with calibration, not disagreement alone.',E17='3 devices, 4 earlier unlabeled histories, 16 two-primitive experiments, 8 balanced earlier repeats, five experiments per episode. Acquisition log score gain/10, 0.8 reliable or cost 12 censored. Other prior/variance/count/history permutations are counterfactual. Core not directly read by this old selector.',E18='All 178 stored, archive 40 original passes. Match old verification requirements cumulatively, require cross-branch and actual independent-subject transplant, improvement after interference and under relevant independent shifts, no downgrade if impossible. No L3 on proxies.',E19='ACEDAC internal simulator codes correspond to phases A B C D A B, 6x48, no reset or change signal, 7 arms; linear same count and state shape, replay extra updates disclosed.',novelty='Monitor after completion. First switch after prediction success, discrepancy of consensus and feedback, new pair, action differences after hypothesis replacement. Independent seed replication required; exclude designed policy, post hoc, count and heuristic explanations; no open creation from rule output. No deployment.'))
 else:runset('study',verify7(file)['seeds'],run,file)

