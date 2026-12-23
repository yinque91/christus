import json
def mean(d):
 if 'ci' in d:return round(d['mean'],6)
 return {k:mean(v) for k,v in d.items()}
def read(k):return json.load(open(k+'_XI.json'))
x=mean(read('RESULTS')['arms'])
for k,m in x.items():
 print(k,m['all'],m['switchRate'])
print([(k,x['full'][k]['risk'],x['native'][k]['risk'],x['full'][k]['old']) for k in ['stable','changed','outlier']])
for k in ['HISTORY','PROCESS','TRANSFER']:
 print(k,mean(read(k)['summary']))

