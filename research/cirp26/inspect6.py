from init6 import read
def means(d):
 if 'mean' in d and 'ci95' in d:return round(d['mean'],6)
 return {k:means(v) for k,v in d.items()}
def report(k):return means(read(k+'_VI.json')['summary'])
for k,v in report('CAUSAL_IDENTIFICATION').items():
 print(k,[[j]+[a.get(m,'-') for m in ('brier','initial','selfRecall','externalRecall','balanced','bits','ece','confidence','cost')] for j,a in v.items()])
print(report('STRUCTURE_FORMATION'))
print(means(read('RESULTS_VI.json')['challenge']))
for k,v in report('TRANSFER').items():print(k,v['mean'],v['interference']['zero'],v['fresh']['zero'])
print('full',report('TRANSFER')['full'])
print(report('PREFERENCE'));print(report('CORE_AUDIT'))
for a,v in report('STATE').items():print(a,v)
q=read('STRUCTURE_FORMATION_VI.json');h=[(n,i,u) for n,v in zip(q['seeds'],q['nodes']) for i,u in enumerate(v) if u['passes']]
print(len(h),len([u for n,i,u in h if u['nested']]),sum(u['BrierGain']>0 for n,i,u in h),sum(u['BrierGain'] for n,i,u in h),h[:1])
