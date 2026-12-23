from base8 import *
def compact(d):
 if isinstance(d,dict):
  if 'ci' in d:return round(d['mean'],5)
  return {k:compact(v) for k,v in d.items()}
 return d
def show(g):
 k='A' if g=='discovery' else 'C'
 with gzip.open(folder(k)/(g+'-stats.gz')) as f:d=json.load(f)
 print(g)
 s=compact(stat([r['scores'] for r in d['rows']]))
 print('train',s['training'])
 for t,m,keys,cols in [('evidence','learn','ABCDEFGH',['final','brier','tail']),('revision','learn','ABCDEFGH',['after','speed','retention','falseFlip']),('active',None,None,['pre','hits','rate','held','downgrade','changed']),('long',None,None,['relapse','endRelapse','loss','oldLoss','forget','contribution','swap'])]:
  a=s[t][m] if m else s[t]
  print(t,cols,{k:[a[k][j] for j in cols] for k in (keys or a.keys())})
 print('memory',[(k,[a[c]['brier'] for c in ('echo','fresh')],a['A']['final'],a['B']['final']) for k,a in s['evidence'].items()])
 print('transfer',[(k,v['all']['future']) for k,v in s['transfer'].items()])
 print('shift',[(k,v['correct']['after'],v['preserve']['after'],v['preserve']['falseFlip']) for k,v in s['revision'].items()])
 print('core',{k:[v[j] for j in ['early','late','held','proposalDiff']] for k,v in compact(stat([r['core'] for r in d['rows']])).items()})
 print('extra',compact(read(folder(k)/'sensitivity.json')['summary']))
 print('long',s['long']['learn']['trajectory'])
 print('objectives',d['primary'])
if __name__=='__main__':show(sys.argv[1])
