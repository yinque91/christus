from fork import *
from collections import Counter
import re,datetime
def gitblob(b):return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def run():
 remote=dict(x for f in R.glob('remote*.json') for x in read(f))
 matches={}
 for name,tag in remote.items():
  if '/05-VM/' in name:loc=V/name.split('/05-VM/')[1]
  elif '/04-Development/' in name:loc=V.parent/name.split('/04-Development/')[1]
  else:loc=R/'runtime-source'/name
  if loc.is_file():
   b=loc.read_bytes()
   matches[name]='exact' if gitblob(b)==tag else ('LF' if gitblob(b.replace(b'\r\n',b'\n'))==tag else 'different')
 sources={};logs={};branches={};missing=[];paths={};words=[];llm=[]
 for stage in sorted([p for p in V.iterdir() if p.is_dir() and p!=R and p.name!='__pycache__']+[V.parent/'Affect09',V.parent/'Synthesis08']):
  for p in stage.rglob('*'):
   if not p.is_file() or '__pycache__' in p.parts or 'deps' in p.parts:continue
   n=p.relative_to(V.parent).as_posix()
   if p.suffix=='.py' or stage.name=='CIRP10' or p.suffix in ('.jsonl','.log','.md','.json','.cirp'):
    sources[n]=sha(p)
   if p.suffix in ('.jsonl','.log'):
    num=0;bad=0;ev=Counter();steps=[];calls=0
    with p.open('rb') as f:
     for ln in f:
      num+=1
      for word in ['内疚','愧疚','guilt','remorse']:
       if word.encode() in ln.lower():words.append([n,num,word])
      if p.suffix=='.log':
       hits=re.findall(rb'\b(4[0-9]{3})\b',ln)
       if hits:steps.extend(map(int,hits))
       continue
      try:x=json.loads(ln)
      except Exception:bad+=1;continue
      if not isinstance(x,dict):continue
      ev[str(x.get('event',x.get('mode','other')))[:50]]+=1
      step=x.get('step',x.get('step_before',x.get('core_step')))
      if type(step)==int and step>=4000:steps.append(step)
      calls+=int(bool(x.get('model_calls') or x.get('qwen_calls') or x.get('llm_calls')))
    logs[n]=[num,bad,dict(ev),[min(steps),max(steps)] if steps else [],calls]
   if p.name=='long02.db':
    if Path(str(p)+'-wal').exists() and Path(str(p)+'-wal').stat().st_size:missing.append([n,'wal']);continue
    try:
     a=db(p);rows=[json.loads(v) for v, in a.execute('select data from observed order by seq')]
     a.close();recent=[r for r in rows if r['step']>=4000]
     if not recent:continue
     branches[n]={'n':len(rows),'step':rows[-1]['step'],'kinds':Counter(r['kind'] for r in recent),'status':Counter(r['status'] for r in recent),'unique':len({r['id'] for r in rows})}
     paths[n]=[[r['step'],r['id'],r['kind'],r['status'],r.get('core_hash')] for r in recent]
     for r in recent:
      if re.search('内疚|愧疚|guilt|remorse',json.dumps(r,ensure_ascii=False),re.I):words.append([n,r['step']])
    except Exception as e:missing.append([n,repr(e)])
 for p in (V/'CIRP10'/'data',P/'data'):
  for f in p.glob('E08.json'):
   q=read(f);llm.append([str(f.relative_to(V)),q['calls'],q['model_hash'],q['authority'],sha(f)])
 ancestry={}
 for k,r in paths.items():
  ref=paths['VMDesktop/CIRP11/live/long02.db']
  ancestry[k]=next((a[0] for a,b in zip(r,ref) if a!=b),None)
 m=read(P/'monitor.json');folder=P/'runs'/m['run']
 events=[json.loads(l) for l in (folder/'events.jsonl').read_bytes().splitlines()]
 assert len(events)==2*m['decisions']
 ss=[json.loads(l) for l in (folder/'status.jsonl').read_bytes().splitlines() if json.loads(l)['mode']=='OBSERVED']
 changes=Counter();transitions=[];replies=[]
 for a,b in zip(events[::2],events[1::2]):
  assert a['id']==b['id']
  for key,d in [(a['image'],a['sha']),(a['state'],a['parameters']),(a['packets'],a['wire']),(b['after'],b['sha']),(b['model'],b['parameters'])]:
   assert sha(P/key)==d
  changes[a['options'][a['choice']][0]]+=1
  transitions.append([a['id'],a['options'][a['choice']][0],b['change'],b['mae']])
 for a,b in zip(transitions,transitions[1:]):
  if a[2]==0 and a[1]!=0:replies.append([a,b])
 monitor=dict(histogram=changes,controls=[sum(x['alternatives'][0]!=x['alternatives'][k] for x in ss) for k in [1,2,3]],after_no_change=replies,step=m['step'],count=len(ss))
 write(R/'manifest_audit.json',dict(sha256=sources,logs=logs,paths=paths,remote=matches))
 r=dict(commit='1f488991a3c0cc16406705eb63be31e8a548aa1b',remote_blobs=len(remote),local_matches=Counter(matches.values()),source_hashes=len(sources),logs=len(logs),branches=branches,first_divergence_from_11=ancestry,missing=missing,words=words[:30],llm=llm,monitor=monitor)
 write(R/'audit.json',r);print(len(sources),len(logs),len(paths),len(words),len(missing),len(replies),changes,monitor['controls'],r['local_matches'])
if __name__=='__main__':run()
