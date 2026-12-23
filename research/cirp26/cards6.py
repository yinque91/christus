from pathlib import Path
f=Path('states6.py');s=f.read_text('utf8');a=s.index(' def probe');b=s.index('  tie=',a)
s=s[:a]+''' def cards(pic,loc=0,icon=0):
  # Invariant key code by intensity, equally sized movable glyphs.
  im=pic.copy()
  for t in range(2):
   x=16+64*(t^loc)
   im[...,3:8,x-2:x+3]=168+36*t
   im[...,4:7,x+(-1 if t^icon else 1)]=im[...,0,0][...,None]
  return im
 def probe(qs,j,loc=0,icon=0):
  b=Bench(pairid(n),0,n*500+200+j);pair=cards(b.sample(),loc,icon)
  score=np.mean([q.observe(pair,True)[4]['score'][3:5] for q in qs],axis=0)
  raw=score.copy()
''' +s[b:]
s=s.replace('baseline=mirrors();prior','prior').replace(' # record raw visual asymmetry; use exact group averaging for all tests if cards differ','')
s=s.replace('    rec=[]','    pair=cards(pair);outcome=cards(outcome)\n    rec=[]')
f.write_text(s,'utf8')
