from analyze3 import *
def main():
 kinds='ABCDEF'
 counts=Counter()
 for seed in read(ROOT/'design3.json')['seeds']:
  folder=ROOT/'matched3';info=read(folder/f'{seed}.json');assert digest3(folder/info['path'])==info['sha']
  with zipfile.ZipFile(folder/info['path']) as z:
   loc=ROOT/'formal3';j=read(loc/f'{seed}.json')
   with zipfile.ZipFile(loc/j['file']) as original:
    for k in kinds:
     h=arr(original,k+'/H/trace');a=arr(original,k+'/A/trace')
     t=arr(z,k+'/truth');inp=arr(z,k+'/input')
     counts['no_cortex_tie_flip']+=int((a['scores'].reshape(16,-1).argmax(1)!=a['chosen']).sum())
     for arm in 'AXP':
      m=arr(z,k+'/'+arm)
      if arm=='A':commands=m['command']
      assert np.array_equal(commands,m['command'])
      for step,(i,cmd) in enumerate(zip(m['ix'],commands)):
       old=int(inp['features'][step,i%4,int(h['key'])]>h['cut'][int(h['key'])])
       wrong=bool(cmd and old!=t['latent'][i,3])
       counts[arm+'_contradictions']+=wrong
       counts[arm+'_early']+=int(wrong and step<4)
       counts[arm+'_nonzero']+=bool(cmd)
       # Does the informative intervention target a cue mismatch?
       if k in 'AC':counts[arm+'_discordant']+=int(t['latent'][i,0]!=t['latent'][i,1])
       if k=='A':counts[arm+'_A_only']+=wrong
  assert not blocked
 print(counts);write(ROOT/'specificity3.json',dict(counts))
if __name__=='__main__':main()

