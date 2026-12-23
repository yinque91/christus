from recompute8 import trace,forward,st,flat,read
if __name__=='__main__':
 report=read('ERRATUM_VIII.json')
 biggest=0
 for group,b,t in [('new','C','corrected'),('discovery','A','study'),('confirmation','C','study')]:
  nums=read('erratum_protocol8.json')['new'] if group=='new' else read('PROTOCOL_VIII.json')[group]
  flips=0;total=0
  for n,row in zip(nums,report[group]['rows'],strict=True):
   d=trace(b,t,n);biggest=max(biggest,forward(d,n))
   pairs=[]
   for r in d['streams']['transfer']:
    target=r.get('target') or [[1-u for u in v] for v in r['next']]
    pairs.extend(zip(flat(target),flat(r['truth']),flat(r['posterior']['initial']),flat(r['posterior']['learn']),strict=True))
   flips+=sum(x!=y for x,y,*_ in pairs);total+=len(pairs)
   for k,i in [('initial',2),('learn',3)]:
    mse=st.fmean((x[0]-.2-.6*x[i])**2 for x in pairs)
    biggest=max(biggest,abs(row['transfer'][k]-mse))
  print(group,len(nums),flips,total,flips/total)
 print('maximum error',biggest);assert biggest<1e-12

