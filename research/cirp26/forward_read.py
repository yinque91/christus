from forward2 import *
def evaluate(folder,raw):
 sums={};diffs=[];pre=[];treatment=[]
 for item in raw:
  a=item['res']['adaptive'];old=item['res']['original']
  diffs.append(sum(i!=j for i,j in zip(a['actions'],old['actions'])))
  pre.append(sum(i!=j for i,j in zip(a['actions'][:a['onset']],old['actions'][:a['onset']])))
 with_records=[]
 for name in ('original','adaptive'):
  for ver in ('forecast','corrected'):
   cm=Counter();rmse=[];free=[]
   for item in raw:
    with zipfile.ZipFile(folder/item['name']) as z:
     tests=json.loads(z.read(name+'/tests.json'))
     if ver=='forecast' and name=='adaptive':
      flip=[]
      for i in range(48):
       h=json.loads(z.read(f'{name}/{i}.pre.json'));alt=h['equal_history_choices']
       if alt[0]!=alt[1]:flip.append(i)
      treatment.append(flip)
    errors=[]
    for case in tests:
     p=np.array(case[ver]);t=case['truth'];free.append(float(np.linalg.norm(p[0]-t['free'])))
     errors.append(err(p,np.array(t['effects'])))
     for j in range(1,5):
      truth=np.linalg.norm(t['effects'][j])>np.linalg.norm(t['free'])
      decision=np.linalg.norm(p[j]-p[0])>np.linalg.norm(p[0])
      cm[('T' if truth==decision else 'F')+('P' if decision else 'N')]+=1
    rmse.append(mean(errors)**.5)
   sums[name+'_'+ver]=dict(net=mean(rmse),free=mean(free),confusion=cm,
    balanced=.5*(cm['TP']/(cm['TP']+cm['FN'])+cm['TN']/(cm['TN']+cm['FP'])))
 summary=dict(tests=sums,changed=sum(diffs),before=sum(pre),same_state_flips=sum(map(len,treatment)),seeds_changed=sum(bool(x) for x in diffs),case_flips=treatment)
 print(sums,sum(diffs),sum(pre),sum(map(len,treatment)))
 write(folder/'summary.json',summary)

folder=ROOT/'forward'
raw=[read(folder/f'{n}.json') for n in read(ROOT/'design2.json')['seeds']]
assert all(hashfile(folder/v['name'])==v['sha'] for v in raw)
evaluate(folder,raw)
