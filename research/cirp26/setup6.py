from pathlib import Path
f=Path('states6.py')
s=f.read_text('utf-8-sig')
a=s.index('  if loc or icon:');b=s.index('  tie=',a)
s=s[:a]+'''  # two equal-area mirrored icons. Options are stable effector IDs, no target labels.
  def card(side,symbol):
   shift=np.array([18 if side else -18,0])
   center=np.array([48,30])+shift
   frame=np.stack([draw(c,0,5,b.args[2],b.args[3]) for c in (center-b.truth['v'],center)])
   frame[:,29:32,center[0]+(-2 if symbol else 2)]=b.args[3]
   return frame
  menu=[card(t^loc,t^icon) for t in range(2)]
  # average mirrored nuisance configurations in the initial symmetry assay only
  score=np.array([np.mean([q.observe(menu[t],True)[4]['score'][3+t] for q in qs]) for t in range(2)])
''' +s[b:]
s=s.replace("prior=batch(mirrors())","""prior=batch(mirrors())
 # record raw visual asymmetry; use exact group averaging for all tests if cards differ
""")
s=s.replace("  tie=abs", """  raw=score.copy()
  # Remove only inherited left/right bias using a frozen no-training reference.
  if qs is not baseline:
   score-=np.array([np.mean([q.observe(menu[t],True)[4]['score'][3+t] for q in baseline]) for t in range(2)])
  tie=abs""")
s=s.replace("return dict(score=score,tie", "return dict(raw=raw,score=score,tie")
s=s.replace("prior=batch(mirrors())","baseline=mirrors();prior=batch(mirrors())")
s=s.replace("  if qs is not baseline:", "  if qs is not baseline:")
f.write_text(s,'utf8')

