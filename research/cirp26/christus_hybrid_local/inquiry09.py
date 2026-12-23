"""Nested in AutonomousLoop. Predictive disagreement, independent of action names."""
from . import continuity as old
from .autonomous import LearningGoal
from .prospection import imagine,finish
from .proposal import ActionArbitrator
from . import long02
from world01 import space
from network01 import log
from video09 import ROOTS,accepts
import collections, math, statistics, random, time
from urllib.parse import urlsplit

def entropy(p):
    return -sum(x*math.log2(x) for x in p if x>0)

def mix(w,p,q):
    return {k:(1-w)*v+w*q[k] for k,v in p.items()}

def bits(w,p,q):
    # Jensen–Shannon divergence = expected reduction in binary model entropy.
    if p==q:return 0.
    return max(0.,entropy(mix(w,p,q).values())-(1-w)*entropy(p.values())-w*entropy(q.values()))

def distribution(ys,labels):
    c=collections.Counter(ys)
    return {y:(c[y]+.5)/(len(ys)+len(labels)/2) for y in labels}

def settle(pred,y,uid):
    p,q,w=pred['pool'],pred['context'],pred['posterior']
    if y not in p:y='*'
    mean=mix(w,p,q)
    updated=w*q[y]/mean[y]
    def loss(z):return 1+sum(v*v for v in z.values())-2*z[y]
    return dict(uid=uid,observed=y,before=w,posterior=updated,
                realized_bits=entropy([w,1-w])-entropy([updated,1-updated]),
                pooled_loss=loss(p),context_loss=loss(q),mixture_loss=loss(mean),
                favored='context' if updated>.5 else 'pooled' if updated<.5 else 'undecided')

def predict(state,key,p,q,initial=None):
    previous=state['beliefs'].get(key,{})
    w=previous.get('posterior',.5)
    return dict(question=key,pool=p,context=q,posterior=w,bits=bits(w,p,q),
                prior=previous.get('uid'),initial=initial or [p,q])

def feature(frame,f):
    obs=[x[f] for _,_,x in frame if f in x]
    threshold=statistics.median(obs) if all(isinstance(v,(int,float)) for v in obs) else None
    return lambda x: None if f not in x else (str(x[f]>threshold) if threshold is not None else str(x[f]))

def conditional(train,context,f):
    # A common support, including a bucket for a never encountered result.
    if f not in context or not any(f in x for _,_,x in train):return
    bucket=feature(train,f)
    level=bucket(context)
    sample=[(i,y,bucket(x)) for i,y,x in train if f in x]
    ys=[y for _,y,k in sample];here=[y for _,y,k in sample if k==level]
    if len(set(ys))<2 or not here or len(here)==len(ys):return
    names=sorted(set(ys)|{'*'})
    return (distribution(ys,names),distribution(here,names))

def archived(groups,state):
    # Only pass the next pre-action state to the proposer; never the held-out label.
    out={}
    for family,rows in groups.items():
        cut=len(rows)//2
        t=cut+state['seen'].get(family,0)
        if not cut or t>=len(rows):continue
        train=rows[:t];target=rows[t][0];x=rows[t][2]
        for f in sorted(x):
            pair=conditional(train,x,f)
            if not pair:continue
            prior=conditional(rows[:cut],x,f)
            key=old.digest(['archive',family,f])
            pr=predict(state,key,*pair,initial=list(prior) if prior else [pair[0],pair[0]])
            ident=old.digest([key,target])
            out[ident]=dict(kind='REFLECT',topic=family,field=f,pred=pr,
                refs=[train[0][0],train[-1][0]],origin='disagreement_about_observed_outcome',
                n=t,next_id=target,question=key,scope='one archived decision; no external action')
    return out

def source(w,uid):
    return urlsplit(w['index'].get(uid,{}).get('url') or '').hostname or ''

def receipts(rows,w):
    items=[]
    for r in rows:
        k=r['kind']
        if k not in ('READ','COMPARE','RECALL'):continue
        receipt=r.get('web_experience') or {}
        if not receipt:continue
        obs=receipt['observation'];refs=receipt['antecedents']
        if k=='READ':
            y=next((x['truth'] for x in w['methods'] if x['uid']==r['id']),None)
            if y is None:continue
            host=source(w,r['id'])
        elif k=='RECALL':
            if not refs:continue
            ref=refs[0];host=source(w,ref)
            idx=w['index'].get(ref,{})
            y=obs.get('recalled')==ref and any(a.get('sha256') and a['sha256']==idx.get('hash') and a.get('url')==idx.get('url') for a in obs.get('source_memory',{}).get('requests',[]))
        else:
            if not obs.get('comparison'):continue
            y=bool(obs['comparison']['shared']);host='|'.join(sorted(source(w,z) for z in refs))
        items.append((k,host,str(int(y)),r['step'],r['id']))
    return items

def public_options(u,state,rows,blocked):
    m=old.model(u);w=space(u)
    out=old.affordances(u,{},m)
    for href in ROOTS:
        if urlsplit(href).hostname in state['catalogues']:
            out[old.digest(['read',href])]=dict(kind='READ',topic=urlsplit(href).hostname,
                argument=href,refs=[],origin='available_environment_index')
    for uid,links in state['links'].items():
        for href,title in links:
            if accepts(href) and href not in ROOTS:
                out.setdefault(old.digest(['read',href]),dict(kind='READ',topic=title,argument=href,
                   refs=[uid],origin='encountered_video_page'))
    examples=receipts(rows,w)
    for ident,v in list(out.items()):
        k=v['kind'];refs=v['refs']
        host=urlsplit(v['argument']).hostname if k=='READ' else '|'.join(sorted(source(w,z) for z in refs))
        if (ident in m['considered'] or (k=='READ' and
          (host in blocked or host in m.get('unavailable',[]) or v['argument'] in m['sources']))):
            del out[ident];continue
        history=[a for a in examples if a[0]==k]
        if not history:
            del out[ident];continue
        def predictions(h):
            return [distribution([a[2] for a in subset],['0','1']) for subset in (h,[a for a in h if a[1]==host])]
        key=old.digest(['observation',k,host])
        pr=predict(state,key,*predictions(history),initial=predictions([a for a in history if a[3]<=state['fork']]))
        v.update(pred=pr,question=key,host=host,n=len(history),evidence=[a[4] for a in history],
                 scope={'READ':'new usable document','COMPARE':'lexical overlap','RECALL':'source identity match'}[k])
    return out

def offered(loop,rows):
    u=loop.session.unified;state=old.model(u)['inquiry09']
    out=archived(loop.groups09,state)
    from .reconsider import discover
    out.update(discover(state,loop.groups09,out))
    out.update(public_options(u,state,rows,loop.public_reader.denied))
    return out

def deficit(offers):
    # Every distinct live question has one vote regardless of its link count.
    questions={v['question']:v['pred']['posterior'] for v in offers.values()}
    return statistics.mean(entropy([p,1-p]) for p in questions.values()) if questions else 0.

def choices(offers,seed,allowed=True,mode='live'):
    options=[]
    for key,v in offers.items():
        if mode=="original_only" and v.get("derived"):continue
        if v['kind']=='READ' and not allowed:continue
        if mode=='no_catalogues' and v.get('host') in {urlsplit(z).hostname for z in ROOTS}:continue
        pred=v['pred']
        gain=pred['bits']
        if mode=='same_forecast':gain=0.
        if mode=='no_odds':gain=bits(.5,pred['pool'],pred['context'])
        if mode=='initial_only':gain=bits(.5,*pred['initial'])
        options.append(LearningGoal(key,v['kind'],v['topic'],'',0,gain,0,False,v['origin'],
            dict(v,continuous08=True,inquiry09=True,expected=gain)))
    random.Random(seed).shuffle(options)
    options.append(LearningGoal('wait09','WAIT','','',0,0,0,False,'no observation',
        dict(continuous08=True,inquiry09=True,refs=[],expected=0)))
    return options

def project(u,goals,forecasts,needs):
    # No class-dependent clipping. Project only the measured information channel.
    for g,f in zip(goals,forecasts):
        expected=g.information_gain/u._n09
        v=dict(needs,epistemic=max(0.,needs['epistemic']-expected))
        f.update(next=v,repeat=dict(v),evidence_delta=expected,revision=0.)
        if g.kind=='WAIT':f['uncertainty']=1.

def prepare(loop,catalogues,fork):
    u=loop.session.unified
    m=old.model(u)
    state=m.setdefault('inquiry09',dict(fork=fork,seen={},beliefs={},links={},catalogues=catalogues,
          episodes=[],reads=0,identity=u.subject_id,history_goals=list(u.active_goals)))
    assert state['identity']==u.subject_id and state['fork']==fork
    rows=long02.ledger(u)
    loop.groups09=old.facts([r for r in rows if r['step']<=m['origin']])
    # Use the actual sign of inherited prediction errors as a second research target.
    for r in rows:
        if m['origin']<r['step']<=fork:
            x={k:v for k,v in r['before'].items() if k.startswith('core.') or k in ('curiosity','stress_load','fatigue','frustration')}
            x['operation']=r['kind']
            error=r['error']['epistemic']
            loop.groups09['epistemic_forecast'].append((r['id'],'overestimated' if error>0 else 'underestimated' if error<0 else 'matched',x))
    if 'contrasts' not in state:
        import json
        from network01 import BASE
        state['contrasts']={}
        for r in map(json.loads,(BASE/'events09.jsonl').read_bytes().splitlines()):
            if r['event']=='commit':options=r['offers']
            if r['event']=='outcome' and 'archive_id' in r['action']['actual']:
                from .reconsider import record
                record(state,r['action'],[v for v in options.values() if v.get('next_id')==r['action']['actual']['archive_id']])
    loop.continuous08=True;loop.inquiry09=True
    loop.indicator=lambda *a:None
    loop._cues08={r['id']:r['before'] for r in rows}
    u._cues08=loop._cues08
    return state

def cycle(loop):
    s=loop.session;u=s.unified;m=old.model(u);state=m['inquiry09']
    uid=loop._decision_id
    start=time.monotonic();stamp=time.time()
    rows=long02.ledger(u)
    offers=offered(loop,rows)
    if not state['episodes']:
        log('events09.jsonl',event='measurement',before=u.need_state.to_dict(),uncertainty=deficit(offers))
    u.need_state.epistemic.satisfaction=1.-deficit(offers)
    u._n09=max(1,len({v['question'] for v in offers.values()}))
    seed=loop.seed09+len(state['episodes'])
    allowed=state['reads']<loop.max_reads
    u._frozen02=rows
    try:
        options=choices(offers,seed,allowed)
        g,plan=imagine(u,options,now=stamp)
        control={}
        def choose(mode,avail):
            return imagine(u,choices(offers,seed,avail,mode),now=stamp)[0].goal_id
        for mode in ['same_forecast','no_odds','initial_only','no_catalogues']:
            control[mode]=choose(mode,allowed)
        control['original_only']=choose('original_only',allowed)
        control['uncapped']=choose('live',True)
        active=u.active_goals
        try:
            u.active_goals=[]
            control['no_labels']=choose('live',allowed)
        finally:u.active_goals=active
    finally:del u._frozen02
    decision=dict(uid=uid,step_before=u.step,selected=g.goal_id,kind=g.kind,topic=g.topic,seed=seed,
        allowed=allowed,controls=control,offers=offers,predicted=plan['selected'],needs=u.need_state.to_dict(),
        available=[z.goal_id for z in options],tied=[z.goal_id for z in options if z.information_gain==g.information_gain])
    if g.kind=='WAIT':
        log('events09.jsonl',event='wait',**decision)
        return dict(step=u.step,kind='WAIT')
    if not ActionArbitrator().evaluate([g.kind],permissions={'reflect','recall','compare','read'})[0].allowed:
        raise PermissionError(g.kind)
    log('events09.jsonl',event='commit',**decision)
    v=offers[g.goal_id];family=g.topic
    if g.kind=='REFLECT':
        target,y,_=loop.groups09[family][v['n']]
        assert target==v['next_id']
        group=[a for a in offers.values() if a.get('next_id')==target]
        state['seen'][family]=state['seen'].get(family,0)+1
        status='archive_checked'
        actual=dict(archive_id=target,result=y,field=v['field'],target=family)
    else:
        loop.prepared08=(g,plan,options)
        status,actual,unused=old.web(loop,g,m)
        group=[v]
        if g.kind=='READ':
            state['reads']+=1
            if accepts(v['argument']) and status=='observed':
                state['links'][uid]=loop.public_reader.page['links']
            y=str(int(space(u)['methods'][-1]['truth']))
            if status!='observed':
                # A blocked transport tells us nothing about a document.
                state['barrier']=status
                group=[]
        elif g.kind=='RECALL':
            y=str(int(actual['identity_match'] and actual['provenance_match']))
        else:
            y=str(int(bool(actual.get('comparison',{}).get('shared'))))
    from .reconsider import settle_group,record
    changes=settle_group(group,y,uid)
    state['beliefs'].update(changes)
    action=dict(uid=uid,kind=g.kind,key=g.goal_id,question=v['question'],field=v.get('field'),
          topic=family,prior_evidence=v['pred']['prior'],changes=changes,actual=actual)
    record(state,action,group)
    state['episodes'].append(action)
    m['considered'][g.goal_id]=uid
    m['observations'][uid]=dict(status=status,topic=family,kind=g.kind,question=v['question'])
    m['last']=uid
    # Register only questions surviving the actual observation. Old records remain intact.
    latest=rows
    if 'web_experience' in plan:
        latest=rows+[dict(kind=g.kind,id=uid,step=u.step+1,web_experience=plan['web_experience'])]
    following=offered(loop,latest)
    state['open']={z['question']:dict(topic=z['topic'],field=z.get('field'),last=z['pred']['prior'],
                   test=z.get('next_id'),bits=z['pred']['bits']) for z in following.values() if z['pred']['bits']>0}
    u.active_goals=list(state['open'])
    u.need_state.epistemic.satisfaction=1.-deficit(following)
    plan['discovery']=dict(inquiry09=True,goal=g.goal_id,origin=v['origin'],refs=v['refs'],
          outcome=action,prior=v['pred']['prior'],topic=family,new_options=sorted(set(following)-set(offers)))
    h=finish(s,plan,status,start,uid)
    ck=loop.save09(s)
    log('events09.jsonl',event='outcome',uid=uid,step=u.step,action=action,status=status,
      delta=h['delta'],core=h['core_hash'],checkpoint=ck,new_questions=sorted(set(state['open'])-{a['question'] for a in offers.values()}))
    return dict(step=u.step,kind=g.kind,topic=family,field=v.get('field'),status=status,
                posterior=changes.get(v['question'],{}).get('posterior'),matched_prior=bool(v['pred']['prior']))

