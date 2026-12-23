from runtime10 import *
from collections import Counter
def pairs(folder):
 events=list(map(json.loads,(folder/'events.jsonl').read_bytes().splitlines()))
 assert len(events)%2==0
 for d,r in zip(events[::2],events[1::2]):
  assert d['id']==r['id']
  for f,h in [(d['image'],d['sha']),(r['after'],r['sha']),(d['state'],d['parameters']),(r['model'],r['parameters']),(d['packets'],d['wire'])]:
   assert sha(ROOT/f)==h
  yield d,r
def evaluation():
 source=ROOT/'runs/trial'
 report={};samples=[];controls=[];ro=lambda p:sqlite3.connect(p.as_uri()+'?immutable=1&mode=ro',uri=True)
 ledger=ro(STATE/'long02.db');db=ro(STATE/'subject/storage/wphr.db')
 summary=[];checkpoints=0
 for seed in protocol['pairs']:
  losses={};images={}
  for role in ('active','random'):
   folder=source/(str(seed)+role);passive=baseline()
   for d,r in pairs(folder):
    if d['index']==1:images[role]=pixels(d['image'])
    pic=pixels(d['image']);after=pixels(r['after'])
    b=Cortex.restore(d['state']);opts=targets(pic)
    assert opts==d['options']
    if role=='active':
     passive.prepare(pic);passive.learn([0,0,0],after,r['seconds'],r['cpu'])
     a=copy.deepcopy(b);a.prepare(pic);ix,score,pred=a.select(opts)
     assert ix==d['choice'] and np.allclose(pred[ix],d['predicted'],atol=1e-12)
     for chan in range(10):
      m=copy.deepcopy(b);m.off=(chan,);m.prepare(pic)
      sel,x,q=m.select(opts)
      assert not m.net.wire[chan].any() and not m.net.wire[:,chan].any()
      controls.append(dict(id=d['id'],seed=seed,index=d['index'],channel=chan,changed=sel!=ix,
        prediction=float(np.max(abs(q-pred))),attention=float(np.max(abs(m.attention-a.attention))),
        retrieval=a.retrieved!=m.retrieved,score=float(np.max(abs(score-x)))))
     if r.get('checkpoint'):
      entry=json.loads(ledger.execute('select data from observed where uid=?',(r['id'],)).fetchone()[0])
      assert entry['core_hash']==r['core'] and entry['discovery']['decision']['id']==d['id'] and entry['step']==r['step']
      ck=db.execute('select path from checkpoints where sha256=? and step=?',(r['checkpoint'],r['step'])).fetchone()
      assert ck and sha(Path(ck[0]))==r['checkpoint']
      checkpoints+=1
    samples.append(dict(seed=seed,role=role,decision=d,result=r))
   if role=='active':losses['passive']=float(np.mean(test(passive,sequences()[1])))
   losses[role]=float(np.mean(test(Cortex.restore(r['model']),sequences()[1])))
  summary.append(dict(seed=seed,initial_mae=float(abs(images['active']-images['random']).mean()),**losses))
 layout=list(pairs(source/'layout'));paths=[Path(d['image']) for d,r in layout]
 a=recon(baseline(),paths);b=recon(Cortex(),paths)
 report['E05']=dict(learned=a,random=b,passed=a<b,n=len(paths))
 means={k:float(np.mean([v[k] for v in summary])) for k in ('active','passive','random')}
 report['E06']=dict(pairs=summary,mean=means,passed=means['active']<min(means['random'],means['passive']))
 report['channels']={}
 for i in range(10):
  c=[r for r in controls if r['channel']==i]
  report['channels'][str(i)]=dict(changed=sum(x['changed'] for x in c),pred=max(x['prediction'] for x in c),
    attention=max(x['attention'] for x in c),retrieval=sum(x['retrieval'] for x in c))
 c=report['channels'][str(R)]
 report['E04']=bool(c['changed'] and c['pred']>1e-7)
 report['E09']=dict(exact=sum(x['role']=='active' for x in samples),ties=sum(x['role']=='active' and x['decision']['scores'].count(max(x['decision']['scores']))>1 for x in samples))
 report['E01']=dict(checkpoints=checkpoints,calls=0,passed=any(r['result'].get('checkpoint') and r['result']['change']>0 and r['result']['parameters']!=r['decision']['parameters'] for r in samples))
 report['resources']={k:sum(x['result'][k] for x in samples)+sum(r[k] for d,r in layout) for k in ('total_cpu','seconds','elapsed')}
 report['actions']=dict(Counter(x['decision']['options'][x['decision']['choice']][0] for x in samples if x['role']=='active'))
 # Diagnostic only. CIRP/1 sends the prior state, so evaluate at one additional event too.
 m=baseline();q=init(m.core)
 for r in load().self_state['prospection_v1']['senses']['audio']['rows']:q.hear([r[k] for k in ('level','peak','spectrum')])
 probe=sequences()[0][:8]
 def later(n,p):
  y=copy.deepcopy(n);y.prepare(pixels(p));y.prepare(pixels(p))
  return y.net.wire[V].ravel()
 report['lag_diagnostic']=[float(unit(later(m,p))@unit(later(q,p))) for p in probe]
 report['anchor_unique']=len({sha(p) for p in probe})
 ledger.close();db.close()
 print(json.dumps(report))
 report.update(controls=controls,samples=samples)
 with (data/'paired.json').open('x',encoding='utf8') as f:json.dump(report,f,indent=1)
if __name__=='__main__':evaluation()
