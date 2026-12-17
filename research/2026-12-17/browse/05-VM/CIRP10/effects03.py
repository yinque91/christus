"""Avoid re-issuing the same local evidence note. Both original side effects remain distinct."""
from urllib.parse import urlsplit
import json
def route(arg):
 u=urlsplit(arg)
 if u.hostname=='doi.org' and u.path.startswith('/10.'):
  return u.path.split('/')[1].lower()
def observe(book,record):
 if record['action_type']!='READ':return
 key=route(record['selected_goal']['signals']['argument'])
 if not key:return
 error=record['observation'].get('error','')
 if 'previously denied' in error or 'HTTP 403' in error:y=1
 elif record['result']=='observed':y=0
 else:return # timeouts cannot establish an access policy
 book.setdefault(key,[]).append([record['experience_id'],y])
 return y
def estimate(book,arg):
 group=book.get(route(arg),[])
 return (1+sum(y for _,y in group))/(2+len(group))
def fingerprint(topic,c):
 # Same two sources, provisional interpretation and uncertainty. Do not merge new evidence.
 return json.dumps([topic,sorted(c['ids']),sorted(c['shared']),sorted(c['unresolved']),c.get('scope'),c.get('independence')],ensure_ascii=False)
def review(kind,topic,arg,index,issued,denied):
 if kind in ('READ','OBSERVE') and urlsplit(arg).hostname in denied:return 'previously denied host'
 if kind in ('CREATE','INTERACT') and arg in index:
  c=index[arg].get('comparison')
  if c and fingerprint(topic,c) in issued:return 'identical local note already delivered'
def issued_notes(w):
 issued=set()
 for x in w['index'].values():
  c=x.get('comparison')
  if not c:continue
  for draft in w['drafts']:
   if sorted(c['ids'])==sorted(draft.get('source_ids',[])) and c['shared']==draft.get('cooccurring') and c['unresolved']==draft.get('unresolved'):
    issued.add(fingerprint(draft['topic'],c))
 return issued | set(w.get('delivered03',[]))

