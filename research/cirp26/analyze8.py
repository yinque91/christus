from run8 import *
from compat8 import matched
def branch_arms(t):
 return ('A','B') if t=='discovery' else ('C','C')
def monitor(n,d,group):
 r=d['active']['paths']['learn'];hits=[j for j,x in enumerate(r['rows']) if x['pre'] and x['hit']]
 changes=[j for j,x in enumerate(r['rows']) if j>=16 and x['alt']!=x['a']]
 trace=d['continued']['learn'];first=hits[0] if hits else None
 def one(i):
  if i is None:return None
  return dict(step=i,trial=r['rows'][i],next=r['rows'][i+1] if i<43 else None)
 e=d['streams']['evidence'];pairs={k:np.array(v['posterior']['learn']) for v in e for k in [v['case']]}
 # Observation only. No candidate is returned to a learner.
 return dict(seed=n,parent=pid(n),record=read(folder(group)/f'study-{n}.idx'),firstSuccessfulContradiction=one(first),firstHistoryChange=one(changes[0] if changes else None),eligible=sum(x['pre'] for x in r['rows'][16:]),hits=len(hits),historyChanges=len(changes),gateMean=np.mean([x['gate'] for x in trace['log']],0),gateSd=np.std([x['gate'] for x in trace['log']],0),weightRange=[min(x['w'][0] for x in trace['log']),max(x['w'][0] for x in trace['log'])],llm=d['llm'])
def calc(group,n):
 a,b=branch_arms(group);stamp=sha(root/'PROTOCOL_VIII.json')
 for k,name in [(a,'study'),(b,'core')]:assert read(folder(k)/f'{name}-{n}.idx')['stamp']==stamp
 d=load8(a,'study',n);core=load8(b,'core',n)
 s=scoreA(d);c=scoreB(core)
 # Verify restoration and aligned observations without changing recorded behavior.
 u=d['active']['paths']
 for x,y in zip(u['learn']['rows'],u['noCore']['rows'],strict=True):
  # alt is the evaluator-only matched-history diagnostic, absent sentinel -1 for controls.
  assert 0<=x['alt']<5 and y['alt']==-1
  assert {**x,'alt':-1}==y
 assert [r['a'] for r in u['learn']['rows']]==[r['a'] for r in u['passive']['rows']]
 for arm in d['continued'].values():
  assert [p['t'] for p in arm['probes']]==[312,336,360,384,456,480,504,528]
  assert all(p['tests']['full']==p['tests']['restore'] for p in arm['probes'])
 for k in ('D','E'):assert core['snapshots'][0][k]['w']==core['snapshots'][-1][k]['w']
 t=s['transfer'];e=s['evidence'];v=s['long'];r=s['revision'];a24=s['active']
 sec=dict(lessRepeat=e['learn']['B']['final']-e['learn']['A']['final'],correlated=e['learn']['B']['final']-e['learn']['C']['final'],duplicateView=e['learn']['B']['final']-e['learn']['H']['final'],repeatVsDecay=e['decay']['echo']['brier']-e['learn']['echo']['brier'],independentLoss=e['learn']['B']['brier']-e['original']['B']['brier'],direct=t['plain']['all']['future']-t['learn']['all']['future'],shuffle=t['shuffle']['all']['future']-t['learn']['all']['future'],forget=t['short']['all']['future']-t['learn']['all']['future'],activeLoss=a24['count']['held']-a24['learn']['held'],planner=a24['planner']['held']-a24['learn']['held'],plainCore=c['F']['held']-c['C']['held'],newVsNative=c['A']['held']-c['C']['held'],finalLoss=v['original']['loss']-v['learn']['loss'],finalOld=v['original']['oldLoss']-v['learn']['oldLoss'])
 for k,z in s['long'].items():
  p=z['trajectory'];z['contribution']=p['5']['remove']-p['5']['full']
  z['swap']=p['5']['swap']-p['5']['full']
 return dict(n=n,scores=s,core=c,primary=endpoints(s,c),secondary=sec,novelty=monitor(n,d,a))
def analyze(group):
 seeds=check8()[group];rows=[]
 for n in seeds:
  guard8();rows.append(calc(group,n))
 primary={k:compare([v['primary'][k] for v in rows]) for k in rows[0]['primary']}
 for r in primary.values():
  r['pAdjusted']=min(1.,7*r['p']);r['positive']=bool(r['pAdjusted']<=.05 and r['mean']>0)
 d=dict(seeds=seeds,primary=primary,secondary={k:compare([r['secondary'][k] for r in rows]) for k in rows[0]['secondary']},rows=rows)
 p=folder('A' if group=='discovery' else 'C')/(group+'-stats.gz')
 with gzip.open(p,'xb') as f:f.write(encode(d))
 print(group,primary)
def assemble():
 names=dict(evidence='EVIDENCE_DEPENDENCY',revision='BELIEF_REVISION',transfer='META_LEARNING',active='ACTIVE_FALSIFICATION',core='CORE_RECONSTRUCTION',long='LONGITUDINAL')
 reports={k:{} for k in names};nov={};result={}
 for g,b in [('discovery','A'),('confirmation','C')]:
  with gzip.open(folder(b)/(g+'-stats.gz')) as f:d=json.load(f)
  rows=d.pop('rows');result[g]=dict(**d,paired=[r['primary'] for r in rows])
  nov[g]=[r['novelty'] for r in rows]
  for k in names:
   scores=[r['core'] if k=='core' else r['scores'][k] for r in rows]
   reports[k][g]=dict(seeds=d['seeds'],summary=stat(scores),rows=scores)
   if k=='transfer':reports[k][g]['training']=stat([r['scores']['training'] for r in rows])
 result['replicated']={k:bool(r['positive'] and result['discovery']['primary'][k]['mean']>0) for k,r in result['confirmation']['primary'].items()}
 result['protocol']=sha(root/'PROTOCOL_VIII.json')
 reports['evidence']['E20']=read('CIRP15-A/E20.json')
 for k,n in names.items():put(n+'_VIII.json',reports[k])
 put('NOVELTY_VIII.json',dict(**nov,confirmedOpenMethod=False,scope='Candidate index; weights and scores tied to per-seed archives. No new graph topology allowed.'))
 put('RESULTS_VIII.json',result)
if __name__=='__main__':
 if 'assemble' in sys.argv:assemble()
 else:analyze(sys.argv[1])

