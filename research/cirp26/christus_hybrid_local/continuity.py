"""Continuity experiment. No clock-generated topics, goals, actions or rewards."""
import collections, math, json, hashlib, time, statistics, urllib.parse, os
from .autonomous import LearningGoal
from . import long02
from .prospection import imagine,finish,bank
from .proposal import ActionArbitrator
from world01 import space,proposals,perform,terms,permitted_link,label,forecast
from network01 import log,now,safe,BASE

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()[:24]

def model(u):
    sm=u.self_state.setdefault('self_model',{})
    return sm.setdefault('continuity08',dict(identity=u.subject_id,origin=u.step,
        inherited=dict(active=list(u.active_goals),needs=u.need_state.to_dict(),affect=u.affect_state.to_dict()),
        commitments={},models={},considered={},observations={},consequences={},sources={},last=None,
        estimates={},public_bytes=0,public_calls=0,limits=['descriptive outcome frequencies','no social inference from silence']))

def distribution(labels):
    count=collections.Counter(labels)
    return {k:n/len(labels) for k,n in count.items()}

def entropy(p):
    return -sum(x*math.log2(x) for x in p.values() if x>0)

def facts(rows):
    # Only variables observable BEFORE a decision. No filename, private topic or free text.
    groups=collections.defaultdict(list)
    prev=None
    for r in rows:
        d=r.get('discovery',{})
        if 'continuity08' in d:
            prev=None
            continue
        key=r['kind']
        action=d.get('action')
        features={}
        if isinstance(action,list) and action:features['operation']=str(action[0])
        if isinstance(action,str) and len(action)<32:features['operation']=action
        if isinstance(d.get('choice'),dict):
            choice=d['choice']
            features['operation']=str(choice.get('feature','')).split('/')[0]
        if prev and prev['kind']==key and prev['step']+1==r['step']:
            features['prior_outcome']=prev['status']
        v=d.get('before')
        if isinstance(v,dict):
            for k in ('windows','boxes'):
                if isinstance(v.get(k),list):features[k]=str(len(v[k]))
        for k,z in r['before'].items():
            if k.startswith('core.') or k in ('curiosity','stress_load','fatigue','frustration'):
                features[k]=z
        groups[key].append((r['id'],r['status'],features))
        prev=r
    return groups

def split(rows,f):
    # Forward validation. Fit the partition on the earlier segment only.
    cut=len(rows)//2
    train=rows[:cut];test=rows[cut:]
    values=[x[f] for _,_,x in train if f in x]
    if len(values)<2:return
    threshold=statistics.median(values) if all(isinstance(z,(int,float)) for z in values) else None
    def key(x):
        if f not in x:return None
        return str(x[f]>threshold) if threshold is not None else x[f]
    buckets=collections.defaultdict(list)
    for _,y,x in train:
        k=key(x)
        if k is not None:buckets[k].append(y)
    # No inference from observations lacking a context field.
    if len(buckets)<2 or not any(key(x) in buckets for _,_,x in test):return
    n=sum(map(len,buckets.values()))
    base=distribution([y for b in buckets.values() for y in b])
    H=entropy(base)
    if not H:return
    cond={k:distribution(v) for k,v in buckets.items()}
    divergence=(H-sum(len(b)*entropy(cond[k])/n for k,b in buckets.items()))/H
    if divergence<=1e-12:return
    return dict(base=base,conditional=cond,threshold=threshold,n=n,
        divergence=divergence,levels={k:len(v) for k,v in buckets.items()})

def compare(rows,field,fit):
    def loss(p,y):return sum(v*v for v in p.values())-2*p.get(y,0)+1
    base=fit['base'];threshold=fit['threshold'];pairs=[]
    for uid,y,x in rows[len(rows)//2:]:
        if field not in x:continue
        k=str(x[field]>threshold) if threshold is not None else x[field]
        if k not in fit['conditional']:continue
        p=fit['conditional'][k]
        pairs.append([uid,loss(base,y),loss(p,y)])
    n=len(pairs)
    a=sum(p[1] for p in pairs)/n;b=sum(p[2] for p in pairs)/n
    return dict(count=n,pooled=a,conditional=b,preferred='context' if b<a else 'pooled',
        contradict=max(pairs,key=lambda p:p[2]-p[1]),support=min(pairs,key=lambda p:p[2]-p[1]),
        evidence=[x[0] for x in pairs],scope='later archive, not a new interaction or causal proof')

def reflect_options(groups):
    items={}
    for kind,rows in groups.items():
        fields=sorted({k for _,_,x in rows[:len(rows)//2] for k in x})
        for f in fields:
            fit=split(rows,f)
            if not fit:continue
            # Collapse observationally identical partitions.
            uid=digest([kind,fit['conditional'],fit['levels'],rows[-1][0]])
            if uid in items:continue
            refs=[rows[0][0],rows[len(rows)//2-1][0]]
            items[uid]=dict(kind='REFLECT',topic=kind,field=f,fit=fit,refs=refs,
                uncertainty=fit['divergence'],axis='coherence',origin='inherited_outcome_variation')
    return items

def public(href):
    try:
        a=urllib.parse.urlsplit(safe(href))
        return (a.scheme=='https' and a.hostname in ('en.wikipedia.org','zh.wikipedia.org')
            and not a.query and bool(label(href)))
    except (ValueError,TypeError):return False

def affordances(u,local,m,network=True):
    w=space(u);offers=dict(local)
    # Reuse historical public evidence and the actual OpenWorld generator.
    known={z.get('url') for z in w['index'].values()}|set(m['sources'])
    for g in proposals(u):
        s=g.signals;arg=s.get('argument');refs=s.get('refs',[])
        if not refs or not all(r in w['index'] for r in refs):continue
        if g.kind=='READ':
            if not network or not public(arg) or arg in known:continue
            if not any(arg in w['index'][r]['links'] for r in refs):continue
            if urllib.parse.urlsplit(arg).hostname in m.get('unavailable',[]):continue
            uncertainty=forecast(w,g)['expected']/(1+len(w['concepts'].get(g.topic,[])))
            key=digest(['read',arg])
        elif g.kind=='COMPARE':
            a,b=[set(w['index'][k]['terms']) for k in refs]
            if not a or not b or a==b:continue
            uncertainty=len(a^b)/len(a|b)
            key=digest(['compare',sorted(refs)])
        elif g.kind=='RECALL':
            r=w['index'][arg]
            if not (r['usable'] and r['terms']):continue
            uncertainty=r['uncertainty']
            key=digest(['recall',arg])
        else:continue
        offers[key]=dict(kind=g.kind,topic=g.topic,argument=arg,refs=refs,axis='epistemic',
            uncertainty=uncertainty,origin='public_memory',old_id=g.goal_id)
    return {k:v for k,v in offers.items() if k not in m['considered'] and v['uncertainty']>0}

def evidence(u,local,m):
    offers=affordances(u,local,m)
    # Use residual uncertainty, not a bonus for performing work. An unsuccessful
    # attempt leaves its uncertainty in the estimate even when retries are suppressed.
    for k,v in offers.items():m['estimates'].setdefault(k,[v['axis'],v['uncertainty']])
    for axis in ('epistemic','coherence'):
        xs=[v for key,(a,v) in m['estimates'].items() if a==axis]
        if xs:
            getattr(u.need_state,axis).satisfaction=1-statistics.mean(xs)
    return offers

def availability(u,used,elapsed):
    # Fraction of process time still unoccupied since the last observation.
    # No synthetic per-tick depletion of interests, mood, or social needs.
    if elapsed>0:u.need_state.resource.satisfaction=max(0.,1-used/elapsed)

def goals(u,offers,m,*,cold=False,allowed=True):
    sm=u.self_state['self_model']
    options=[]
    for key,v in offers.items():
        kind=v['kind']
        if kind=='READ' and not allowed:continue
        related=m['consequences'].get(kind,[]) if not cold else []
        prior=sum(a['residual'] for a in related)/len(related) if related else None
        # Retrospective proportion of uncertainty remaining after this type of action.
        context=m['models'].get(v['topic']) if not cold else None
        if context and kind=='REFLECT':
            prior=statistics.mean([context['residual'],prior]) if prior is not None else context['residual']
        if prior is None:
            # Uncalibrated resolution is unknown, not assumed certain.
            prior=0.5
        uncertainty=v['uncertainty']
        # Empirical precision of relational evidence and attended autobiographical cues.
        source_fit=v.get('fit',{})
        n=source_fit.get('n',len(v['refs']))
        precision=n/(n+max(1,len(source_fit.get('levels',{}))))
        mood=u.affect_state.to_dict()
        kernel=[]
        if not cold:
            for uid in v['refs']:
                trace=getattr(u,'_cues08',{}).get(uid,{})
                if trace:kernel.append(1/(1+math.dist([mood[k] for k in mood],[trace.get(k,mood[k]) for k in mood])))
        affinity=statistics.mean(kernel) if kernel else 1.
        antecedents=[] if cold else [m['commitments'][x]['uid'] for x in u.active_goals
           if x in m['commitments'] and key in m['commitments'][x].get('links',[])]
        expected=uncertainty*(1-prior)*precision*affinity
        options.append(LearningGoal(key,kind,v['topic'],'',0,expected,0,False,v['origin'],
            dict(v,antecedents=antecedents,continuous08=True,affinity=affinity,expected=expected,past=prior,source_model=context.get('uid') if context else None)))
    options.append(LearningGoal('wait08','WAIT','','',0,0,0,False,'preserve state',
        dict(continuous08=True,refs=[],expected=0,origin='null alternative',axis=None)))
    return options

def project(u,goals,forecasts,needs,history):
    # Preserve inherited need forecasts. Add only evidence-conditioned, candidate-
    # specific predictions for the two remeasured axes. No action payoff table.
    if all(g.signals.get('inquiry09') for g in goals):
        from .inquiry09 import project as project09
        return project09(u,goals,forecasts,needs)
    m=model(u); counts=collections.Counter(a for a,v in m['estimates'].values())
    for g,f in zip(goals,forecasts):
        axis=g.signals['axis']
        if not axis:
            f.update(next=dict(needs),repeat=dict(needs),uncertainty=1.,revision=0.)
            continue
        estimated=g.signals['expected']/max(1,counts[axis])
        f['next'][axis]=max(0.,needs[axis]-estimated)
        f['repeat'][axis]=f['next'][axis]
        f['evidence_delta']=estimated
        # No extrapolation of a one-off opportunity as repeated benefit.
        # Project measured duty cycle. No fictitious credit for sleeping.
        available=getattr(u,'_availability08',None)
        if available:
            residual=available.get(g.kind,available['typical'])
            remaining=max(0.,u.need_state.resource.target-(1.-residual))
            f['next']['resource']=remaining
            f['repeat']['resource']=remaining

def web(loop,g,m):
    from world01 import public_step
    u=loop.session.unified;w=space(u)
    status,p=public_step(loop)
    obs=p['observation']
    outcome=dict(status=status,source=p.get('source_url'),refs=g.signals['refs'])
    residual=1.
    if g.kind=='READ':
        links=g.signals['argument'];m['sources'][links]=loop._decision_id
        m['public_calls']+=1
        m['public_bytes']+=sum(x.get('bytes',0) for x in loop.public_reader.urls)
        m['last_public']=time.time()
        if obs.get('error'):
            outcome['error']=obs['error'][:180]
            # An unavailable host provides no evidence about its subject matter.
            host=urllib.parse.urlsplit(links).hostname
            m.setdefault('unavailable',[]).append(host)
        if p.get('extracted_concepts'):
            outcome.update(terms=p['extracted_concepts'],new=p['state_revision']['new_terms'])
            # Count distinct public documents only, not automated revisits.
            distinct={w['index'][i]['hash'] for i in w['concepts'].get(g.topic,[]) if w['index'][i].get('hash')}
            residual=1/(1+len(distinct))
    elif g.kind=='COMPARE':
        c=obs.get('comparison')
        if c:
            outcome['comparison']=c
            residual=len(c['unresolved'])/max(1,len(c['shared'])+len(c['unresolved']))
    elif g.kind=='RECALL':
        # Checking provenance is not verifying a claim. Cross-check receipt vs index.
        arg=g.signals['argument'];index=w['index'][arg]
        proof=obs.get('source_memory',{}).get('requests',[])
        same=any(x.get('sha256')==index.get('hash') and x.get('url')==index.get('url') for x in proof if x.get('sha256'))
        outcome.update(identity_match=obs.get('recalled')==arg,provenance_match=same,title=obs.get('title'))
        if same and outcome['identity_match']:residual=0.
    return status,outcome,residual

def introspect(loop,g,m):
    sig=g.signals;topic=g.topic;f=sig['field']
    result=compare(loop.groups08[topic],f,sig['fit'])
    residual=min(1.,result['conditional']/result['pooled']) if result['pooled'] else 1.
    previous=m['models'].get(topic)
    adopted=previous is None or residual<previous['residual']
    if adopted:
        m['models'][topic]=dict(uid=loop._decision_id,field=f,residual=residual,
            estimate=sig['fit'],preferred=result['preferred'],evaluated=result['count'],
            previous=previous['uid'] if previous else None)
    result.update(adopted=adopted,previous=previous and previous['uid'],field=f)
    return 'archive_compared',result,residual

def prepare(loop):
    u=loop.session.unified
    # Cache only the immutable, pre-observation projection; observations always go to long02.
    rows=long02.ledger(u)
    m=model(u)
    assert u.subject_id==m['identity']
    prior=[r for r in rows if r['step']<=m['origin']]
    loop.groups08=facts(prior)
    loop.local08=reflect_options(loop.groups08)
    u._cues08={r['id']:r['before'] for r in rows}
    loop.indicator=lambda *a:None
    loop.continuous08=True

def cycle(loop):
    s=loop.session;u=s.unified;m=model(u);uid=loop._decision_id
    start=time.monotonic();t=time.time();cpu=time.process_time()
    usage=m.get('usage',{})
    if usage:availability(u,usage['cpu'],max(0.,t-usage['start']))
    else:
        # Initial rolling window includes observed inactive time since the
        # inherited subject's last committed transition, not the startup spike.
        prior=bank(u)['last']['outcome'].get('occurred',t)
        availability(u,time.process_time(),max(t-prior,time.monotonic()-loop.boot08))
    u._availability08={k:statistics.median(r['cpu'] for r in v)/loop.min_interval for k,v in m['consequences'].items() if v}
    u._availability08['typical']=statistics.median(u._availability08.values()) if u._availability08 else 0.
    # Physical scheduler and permission constraints, never candidate generation.
    allowed=(m['public_bytes']<loop.max_bytes and m['public_calls']<loop.max_reads and
             t-m.get('last_public',0)>=loop.public_interval and loop.public_reader is not None)
    before=u.need_state.to_dict()
    offers=evidence(u,loop.local08,m)
    if not m.get('migration'):
        m['migration']=dict(before=before,after=u.need_state.to_dict(),step=u.step)
        log('events.jsonl',event='measurement_change',details=m['migration'])
    options=goals(u,offers,m,allowed=allowed)
    # Identical state and time in reversible planning controls. No execution in controls.
    rows=long02.ledger(u)
    u._frozen02=rows
    try:
        g,plan=imagine(u,options,now=t)
        cold,_=imagine(u,goals(u,offers,m,cold=True,allowed=allowed),now=t)
        bare,_=imagine(u,options,history=False,affect=False,now=t)
        # Remove only evidence-linked need gradients on a temporary state, restore before execution.
        original=(u.need_state.epistemic.satisfaction,u.need_state.coherence.satisfaction)
        try:
            u.need_state.epistemic.satisfaction=u.need_state.epistemic.target
            u.need_state.coherence.satisfaction=u.need_state.coherence.target
            neutral,_=imagine(u,options,now=t)
        finally:u.need_state.epistemic.satisfaction,u.need_state.coherence.satisfaction=original
        candidates=[dict(id=o.goal_id,kind=o.kind,topic=o.topic,field=o.signals.get('field'),
              expected=o.information_gain,source=o.signals.get('source_model')) for o in options]
    finally:del u._frozen02
    summary=dict(uid=uid,step_before=u.step,kind=g.kind,goal=g.goal_id,topic=g.topic,field=g.signals.get('field'),
        origin=g.signals['origin'],refs=g.signals['refs'],prior_model=g.signals.get('source_model'),public_allowed=allowed,
        without_cues_or_calibration=cold.goal_id,without_retrieval=bare.goal_id,without_need_gradient=neutral.goal_id,
        needs=u.need_state.to_dict(),affect=u.affect_state.to_dict(),predicted=plan['selected'],candidates=len(options))
    if g.kind=='WAIT':
        # No action, victory, reinforced memory or increment to the subject clock.
        why='no_supported_opportunity' if len(options)==1 else 'selected_against_alternatives'
        if not allowed and len(offers)>len(options)-1 and len(options)==1:why='public_resource_boundary'
        return dict(mode='WAIT',step=u.step,why=why,candidates=len(options),decision=summary)
    if not ActionArbitrator().evaluate([g.kind],permissions={'reflect','recall','compare','read'})[0].allowed:
        raise PermissionError(g.kind)
    log('events.jsonl',event='commit',**summary,offers=candidates)
    u.active_goals=[g.goal_id]
    loop.prepared08=(g,plan,options)
    if g.kind=='REFLECT':status,outcome,residual=introspect(loop,g,m)
    else:status,outcome,residual=web(loop,g,m)
    sig=g.signals
    m['considered'][g.goal_id]=uid
    m['estimates'][g.goal_id][1]=sig['uncertainty']*residual
    m['commitments'][g.goal_id]=dict(uid=uid,topic=g.topic,source=sig['refs'],version=u.step+1,
        unresolved=residual,kind=g.kind,field=sig.get('field'),basis=sig.get('source_model'))
    m['last']=uid
    m['observations'][uid]=dict(status=status,topic=g.topic,kind=g.kind,residual=residual)
    following=evidence(u,loop.local08,m)
    # Lifecycle tracks tentative conclusions even if no further operation is feasible.
    # Persist question identities across sleep and restart. No mandatory follow-up.
    for key,v in m['commitments'].items():
        v['links']=[k for k,p in following.items() if v['uid'] in p.get('refs',[]) or
                    (p['topic']==v['topic'] and p['kind']==v['kind'])]
    u.active_goals=[key for key,v in m['commitments'].items() if v['unresolved'] and v['links']]
    m['open']=sum(c['unresolved']>0 for c in m['commitments'].values())
    spent=time.process_time()-cpu
    m['consequences'].setdefault(g.kind,[]).append(dict(uid=uid,residual=residual,cpu=spent))
    m['usage']=dict(cpu=spent,start=t)
    availability(u,spent,max(time.monotonic()-loop.last_check08,t-m.get('last_cycle_time',prior if not usage else t)))
    m['last_cycle_time']=t
    record=dict(continuity08=True,goal=g.goal_id,origin=sig['origin'],outcome=outcome,
       refs=sig['refs'],antecedents=sig['antecedents'],parent=sig.get('source_model'),topic=g.topic,new_options=sorted(set(following)-set(offers)))
    plan['discovery']=record
    h=finish(s,plan,status,start,uid)
    u._cues08[uid]=h['before']
    m['usage']['cpu']=time.process_time()-cpu
    ck=loop.save08(s)
    log('events.jsonl',event='outcome',uid=uid,step=u.step,kind=g.kind,status=status,
        needs=u.need_state.to_dict(),affect=u.affect_state.to_dict(),effect=record,
        residual=residual,delta=h['delta'],core=h['core_hash'],checkpoint=ck,cpu=m['usage']['cpu'])
    return dict(mode='OBSERVING',step=u.step,uid=uid,kind=g.kind,topic=g.topic,field=sig.get('field'),result=status)
