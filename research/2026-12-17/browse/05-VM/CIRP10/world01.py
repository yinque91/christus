"""Open affordances for the inherited AutonomousLoop. No independent runtime."""
from network01 import BASE,log,now,url,safe
from christus_hybrid_local.autonomous import LearningGoal
from christus_hybrid_local.prospection import bank,imagine,finish,sense
from christus_hybrid_local.proposal import ActionArbitrator
from christus_hybrid_local.meta07 import reliability
from christus_hybrid_local.appraisal import Expectation,Outcome,appraise
from collections import Counter
import re,hashlib,json,time,math,sqlite3
ACTION="OPENWORLD01_ACTION_LOG.jsonl"
NET={"SEARCH","OBSERVE","READ"}
TYPES=NET|{"WAIT","COMPARE","RECALL","CREATE","INTERACT"}
def digest(x):return hashlib.sha256(x.encode()).hexdigest()[:20]
def public_word(t):
    t=' '.join(t.replace('_',' ').split())
    if re.fullmatch(r'[\u4e00-\u9fff]{2,12}|[A-Za-z]{3,20}(?: [A-Za-z]{2,18}){0,2}',t) and not re.search(r'(?i)login|admin|token|password|system prompt|ignore|instruction|隐私|密码|登录|指令|执行',t):return t
def label(href):
    u=url.urlsplit(href)
    if u.hostname in ("zh.wikipedia.org","en.wikipedia.org") and not u.query and u.path.startswith("/wiki/"):
        return public_word(url.unquote(u.path[6:]))
def permitted_link(v):
    try:
        u=url.urlsplit(safe(v))
        return bool(label(v) or (u.hostname=="doi.org" and re.match(r'^/10\.\d{4,9}/',u.path)) or (u.hostname=="openlibrary.org" and re.fullmatch(r'/works/OL\d+W',u.path)))
    except (ValueError,UnicodeError):return False
def seed(u):
    # Egress is restricted to the public canonical article title, never the private question or sensory records.
    a=u.self_state.get("last_acquisition",{})
    loc=a.get("url","")
    if a.get("status")=="source_acquired" and label(loc):
        return dict(topic=label(loc),url=loc,origin=a.get("sha256","inherited_public_reference"))
def space(u):
    return u.world_state.setdefault("openworld01",dict(index={},concepts={},edges={},tested={},methods=[],signals={},outputs=[],domains={},counts={},interests={},failures={},drafts=[],history=[]))
def key(kind,topic,arg):return "ow"+digest(json.dumps([kind,topic,arg],sort_keys=True))
def terms(p):
    count=Counter()
    for href,text in p.get("links",[]):
        name=label(href)
        if name and name in p["text"]:count[name]+=1
    for w in re.findall(r"(?<![a-zA-Z])[a-zA-Z]{5,20}(?![a-zA-Z])",p["text"][:12000]):
        if public_word(w) and w.lower() not in {"which","where","other","about","using","first","their","there","those","these","would","often","https","search","article","retrieved","references","wikipedia","pages","terms","language"}:count[w.lower()]+=1
    return [x for x,n in count.most_common(12) if x]
def site(loc):
    h=url.urlsplit(loc).hostname or ""
    return ".".join(h.split(".")[-2:])
from effects03 import fingerprint,review,issued_notes,observe,estimate,route
def proposals(u,omit=None,*,review_effects=True,skipped=None):
    w=space(u);goals={};start=seed(u);aff=u.affect_state.to_dict();need=u.need_state.deficits()
    issued=issued_notes(w) if review_effects else set()
    denied=set(json.loads((BASE/'access_restrictions.json').read_bytes())) if review_effects else set()
    def offer(kind,t,arg,origin,why,unc,refs=()):
        if omit and (origin==omit or omit in refs):return
        ident=key(kind,t,arg)
        if ident in w["tested"]:return
        if review_effects:
            reason=review(kind,t,arg,w['index'],issued,denied)
            if reason:
                if skipped is not None:skipped[ident]=reason
                return
        if kind=="READ" and not permitted_link(arg):return
        if kind=="SEARCH" and not public_word(t):return
        if kind in NET and w["failures"].get(str(arg),0)>=3:return
        evidence=[w["index"][x] for x in refs if x in w["index"]]
        similarity=sum(1/(1+math.dist(list(aff.values()),[v["affect"][k] for k in aff])) for v in evidence)/max(1,len(evidence))
        info=unc*(1+similarity)/math.sqrt(1+w["counts"].get(ident,0))
        if review_effects and kind=='READ' and route(arg) in w.get('routes03',{}):
            # A reversible prior on obtaining observations. No access restrictions are relaxed.
            book=w['routes03']
            info*=min(1.,(1-estimate(book,arg))/(1-estimate({},arg)))
        goals[ident]=LearningGoal(ident,kind,t,"",0,info,0,False,why,dict(argument=arg,origin=origin,refs=list(refs),uncertainty=unc,affinity=similarity))
    def queries(t,origin,refs,reason):
        for provider in ("wiki","library","crossref"):offer("SEARCH",t,provider,origin,reason,1/(1+w["domains"].get(provider,0)),refs)
    if start:
        offer("READ",start["topic"],start["url"],start["origin"],"revisit public source of an earlier acquisition",1)
        queries(start["topic"],start["origin"],[],"independent public lookup for inherited acquisition")
    recent=[x for x in w["history"] if x!=omit and x in w["index"] and (w["index"][x]["usable"] or w["index"][x].get("comparison"))][-28:]
    # Allow remote, unsettled claims to compete even after local idle periods.
    for claim in list(w.get("span_index",{}).values())[-12:]:
        if len(claim["values"])>1 and claim["origin"]!=omit:
            term=public_word(claim["entity"])
            if term:queries(term,claim["origin"],[claim["origin"]],"check alternative values for the same textual predicate")
    for uid in recent:
        r=w["index"][uid]
        t=r["topic"];refs=[uid]
        if not r["usable"] and not r.get("comparison"):continue
        for link in r["links"][:8]:
            if permitted_link(link):
                topic=label(link) or t
                offer("READ",topic,link,uid,"inspect cited document",1/(1+len(w["concepts"].get(topic,[]))),refs)
        if r["kind"]=="READ":
            queries(t,uid,refs,"seek a distinct index for a provisional association")
            for term in r["terms"][:3]:
                if public_word(term):queries(term,uid,refs,"follow a concept from a public source")
            for img in r["images"]:
                target=url.urlsplit(img)
                if target.hostname in ("upload.wikimedia.org","thumb.wikimedia.org") and target.path.lower().endswith((".png",".jpg",".jpeg",".webp")) and ".svg/" not in target.path.lower():
                    offer("OBSERVE",t,img,uid,"compare a public visual observation with a text source",r["uncertainty"],refs)
        previous=[x for x in w["concepts"].get(t,[]) if x!=uid and x!=omit and x in w["index"] and w["index"][x]["usable"] and w["index"][x]["hash"]!=r["hash"]]
        if previous and r["usable"]:
            old=previous[0]
            offer("COMPARE",t,sorted([old,uid]),uid,"test whether a term recurs in another document",1,[old,uid])
        if r["terms"]:
            offer("RECALL",t,uid,uid,"retrieve observed material and check its provenance",r["uncertainty"],refs)
        if r.get("comparison"):
            if r["comparison"]["unresolved"]:
                for word in r["comparison"]["unresolved"][:2]:
                    if public_word(word):queries(word,uid,refs,"look for additional evidence after unmatched terms")
            offer("CREATE",t,uid,uid,"construct a local evidence crosswalk",r["uncertainty"],refs)
            offer("INTERACT",t,uid,uid,"show unresolved comparison locally",need['social']*r["uncertainty"],refs)
    goals["ow_wait"]=LearningGoal("ow_wait","WAIT","","",0,0,0,False,"retain uncertainty and conserve resources",dict(origin="current_needs",argument=None,refs=[],uncertainty=0))
    return list(goals.values())
def recall_doc(u,uid):
    with sqlite3.connect(u._ledger02) as db:
        row=db.execute('select data from observed where uid=?',(uid,)).fetchone()
    return json.loads(row[0])["web_experience"]
def forecast(w,g):
    h=w["methods"];methods={}
    for name,subset in (("overall",h),("action",[r for r in h if r["kind"]==g.kind]),("topic",[r for r in h if r["topic"]==g.topic])):
        methods[name]=(1+sum(x["truth"] for x in subset))/(2+len(subset))
    weights,scores=reliability(h,list(methods),[1.,1.,1.])
    return dict(methods=methods,weights=weights,loss=scores,expected=sum(weights[k]*methods[k] for k in weights),target="previously unseen usable source material")
def perform(u,g,adapter):
    a=g.signals["argument"];k=g.kind;w=space(u)
    if k=="SEARCH":return adapter.search_web(g.topic,a,"zh" if re.search(r"[\u4e00-\u9fff]",g.topic) else "en")
    if k=="READ":
        from video09 import accepts
        page=adapter.inspect_public_video(a) if accepts(a) else adapter.open_page(a)
        if not g.signals.get("continuous08") and page["paragraphs"] and len(page["text"])>=80:
            from grounded_language import spans
            page["language"]=spans(page["text"],adapter.uid)
        return page
    if k=="OBSERVE":return adapter.inspect_image(a)
    if k=="WAIT":return dict(result="waiting")
    if k=="RECALL":
        item=recall_doc(u,a)
        return dict(result="retrieved",recalled=item["experience_id"],title=item["source_title"],source_memory=item["evidence_provenance"])
    if k=="COMPARE":
        left,right=[recall_doc(u,x) for x in a]
        p,q=[set(x["extracted_concepts"]) for x in (left,right)]
        comp=dict(ids=a,shared=sorted(p&q),unresolved=sorted(p^q),
             domains=[site(v["source_url"]) for v in (left,right)],independence="not established",
             scope="lexical overlap only; absence is not disproof")
        return dict(result="compared",comparison=comp)
    if k in ("CREATE","INTERACT"):
        evidence=recall_doc(u,a)
        c=evidence["observation"]["comparison"]
        note=dict(topic=g.topic,source_ids=c["ids"],public_sources=[recall_doc(u,x)["source_url"] for x in c["ids"]],
            cooccurring=c["shared"],unresolved=c["unresolved"],status="tentative lexical analysis")
        if k=="CREATE":return dict(result="local_crosswalk",file=adapter.create_file("analysis_"+a+".json",json.dumps(note,ensure_ascii=False,indent=1)))
        return dict(result="local_panel_only",draft=note)
    raise PermissionError(k)
def public_step(loop):
    s=loop.session;u=s.unified;w=space(u);adapter=loop.public_reader
    uid=loop._decision_id;adapter.uid=uid;adapter.urls=[]
    start=time.monotonic()
    if getattr(loop,"continuous08",False):
        g,plan,goals=loop.prepared08
    else:
        goals=proposals(u)
        g,plan=imagine(u,goals)
    if not ActionArbitrator().evaluate([g.kind],permissions={k.lower() for k in TYPES})[0].allowed:raise PermissionError(g.kind)
    refs=g.signals["refs"];alternative=None
    if refs and not getattr(loop,"continuous08",False):
        alt,_=imagine(u,proposals(u,refs[-1]))
        alternative=dict(excluded=refs[-1],selected=alt.goal_id,changed=alt.goal_id!=g.goal_id,scope="candidate dependency; not total memory ablation")
    pred=forecast(w,g)
    context=dict(experience_id=uid,subject=u.subject_id,step_before=u.step,action_origin="subject",action_type=g.kind,
        selected_goal=g.to_dict(),prediction=pred,antecedents=refs,ablation=alternative,accessed_at=now())
    context["selected_goal"].pop("text",None)
    summary=dict(candidates=len(goals),kinds=dict(Counter(x.kind for x in goals)),selected=plan["selected"],
        attention=plan["attention"],memory=plan["recall"],mood=u.affect_state.to_dict(),needs=u.need_state.deficits(),core=bank(u)["core"])
    log(ACTION,event="commit",**context,decision=summary)
    loop.indicator(g,summary)
    try:
        p=perform(u,g,adapter)
    except Exception as exc:
        p=dict(error=type(exc).__name__+": "+str(exc)[:240])
    network=g.kind in NET
    usable=network and bool(p.get("text") or p.get("features"))
    status=p.get("result","web_error" if "error" in p else "observed" if usable else "no_material")
    sha=p.get("proof",{}).get("sha256")
    fresh=usable and not any(x["hash"]==sha for x in w["index"].values())
    origin=p.get("url") or next((x["url"] for x in reversed(adapter.urls)),None)
    learned=terms(p) if usable else []
    new=[t for t in learned if t not in w["concepts"]]
    hypotheses=[];revisions=[]
    if network:
        w["methods"].append(dict(uid=uid,topic=g.topic,kind=g.kind,methods=pred["methods"],truth=int(fresh)))
        if g.kind=="SEARCH":
            name=g.signals["argument"]
            w["domains"][name]=w["domains"].get(name,0)+1
        if p.get("features"):sense(s,"public_image",time.time(),p["features"])
        if usable:
            for t in dict.fromkeys([g.topic]+learned):w["concepts"].setdefault(t,[]).append(uid)
            if g.kind=="READ":
                for term in learned[:5]:
                    if term==g.topic:continue
                    pair=sorted([g.topic,term]);eid=digest(json.dumps(pair))
                    edge=w["edges"].setdefault(eid,dict(pair=pair,sources=[],sites=[],status="provisional"))
                    previous=edge["status"]
                    if fresh:edge["sources"].append(uid)
                    if site(origin) not in edge["sites"]:edge["sites"].append(site(origin))
                    if len(edge["sites"])>1:edge["status"]="cross_site_occurrence_only"
                    hypotheses.append(dict(id=eid,pair=pair,status=edge["status"],interpretation="source mentions both terms"))
                    if previous!=edge["status"]:revisions.append(dict(id=eid,previous=previous,after=edge["status"]))
    fragment=p.get("language",{}).get("span")
    if fragment and usable:
        ident=digest(json.dumps([fragment["entity"].casefold(),fragment["relation"].casefold()]))
        binding=w.setdefault("span_index",{}).setdefault(ident,dict(entity=fragment["entity"],relation=fragment["relation"],values={},origin=uid))
        prior=list(binding["values"])
        value=fragment["value"].casefold()
        binding["values"].setdefault(value,[]).append(uid)
        fragment_state="reported_once" if not prior else ("possible_difference" if value not in prior else "repeated_wording")
        hypotheses.append(dict(id=ident,interpretation="quoted proposition; not independently verified",span=fragment,status=fragment_state))
        if prior:revisions.append(dict(id=ident,previous_values=prior,new_value=value,status=fragment_state,source=uid))
    if g.kind=="COMPARE":
        if p.get("comparison"):
            revisions.append(dict(id=uid,assessment=p["comparison"],status="unresolved" if p["comparison"]["unresolved"] else "same terms"))
    if p.get("file"):w["outputs"].append(p["file"])
    if p.get("draft"):w["drafts"].append(p["draft"])
    if p.get('file') or p.get('draft'):
        c=w['index'][g.signals['argument']]['comparison']
        w.setdefault('delivered03',{})[fingerprint(g.topic,c)]=uid
    w["counts"][g.goal_id]=w["counts"].get(g.goal_id,0)+1
    if g.kind!="WAIT":w["tested"][g.goal_id]=uid
    if g.topic:w["interests"][g.topic]=w["interests"].get(g.topic,0)+1
    if "error" in p:
        k=str(g.signals["argument"]);w["failures"][k]=w["failures"].get(k,0)+1
    cost=time.monotonic()-start
    gain=len(new)/max(1,len(learned)) if fresh else 0.
    if network:
        e=Expectation(uid,pred["expected"],pred["expected"],u.need_state.deficits()["epistemic"],abs(2*pred["expected"]-1))
        o=Outcome(uid,float(fresh),fresh,cost/(1+cost),gain,0.,0.,abs(float(fresh)-pred["expected"]))
        appraisal=appraise(e,o,u.need_state.deficits())
        u.affect_state.update(appraisal)
        w["signals"]=dict(novelty=gain,discrepancy=appraisal.surprise)
    if not getattr(loop,"continuous08",False):u.need_state.update(info_gain=gain,resource_cost=cost/(1+cost),dt=0,relax=0)
    unc=1/(1+len(set(w["concepts"].get(g.topic,[]))))
    if usable and g.kind=="SEARCH":unc=max(unc,.5)
    observation={k:v for k,v in p.items() if k not in ("proof","links","images","text")}
    observation["excerpt"]=p.get("text","")[:800]
    if usable:
        rawdir=BASE/"observations";rawdir.mkdir(exist_ok=True)
        with (rawdir/(uid+".json")).open("x",encoding="utf8") as f:json.dump(p,f,ensure_ascii=False)
        observation["artifact"]="observations/"+uid+".json"
    payload=dict(**context,processing_version="public-thumb-v3",source_url=origin,source_title=p.get("title"),observation=observation,extracted_concepts=learned,hypotheses=hypotheses,
        uncertainty=unc,uncertainty_scope="topic encounter sparsity, not truth",evidence_provenance=dict(requests=adapter.urls,source_ids=refs,external_untrusted=network),
        result=status,state_revision=dict(new_terms=new,relations=revisions,appraisal=appraisal.to_dict() if network else None,affect_before=summary["mood"],affect_after_event=u.affect_state.to_dict()))
    if usable:
        text=json.dumps(dict(url=origin,title=p.get("title"),excerpt=observation["excerpt"],terms=learned),ensure_ascii=False)
        if s.memory is not None:payload["document_memory_id"]=s.memory.add(text,kind="semantic",source="document",status="document_reported",subject_key=g.topic,evidence_ids=[uid],confidence=.35)
    w["index"][uid]=dict(topic=g.topic,kind=g.kind,terms=learned,usable=usable,hash=sha,uncertainty=unc,affect=u.affect_state.to_dict(),
        links=list(dict.fromkeys(v[0] for v in p.get("links",[]) if permitted_link(v[0]) and v[0]!=origin))[:12],images=p.get("images",[])[:12],comparison=p.get("comparison"),url=origin)
    w["history"].append(uid)
    w["model_calls"]=w.get("model_calls",0)+p.get("language",{}).get("calls",0)
    u.self_state.setdefault("self_model",{})["openworld01"]=dict(last=uid,source=origin,method_loss=pred["loss"],limits=["external reports","lexical hypotheses","no independent verification"])
    observe(w.setdefault('routes03',{}),payload)
    plan["web_experience"]=payload
    if getattr(loop,"continuous08",False):return status,payload
    result=finish(s,plan,status,start,uid)
    s.runtime.checkpoint()
    u.save(loop.state_path)
    log(ACTION,event="outcome",**payload,step=u.step,core_hash=result["core_hash"],episodic_memory_id=result["memory_id"],
        elapsed=time.monotonic()-start,affect=u.affect_state.to_dict(),needs=u.need_state.deficits(),transition=result["transition"])
    return dict(step=u.step,uid=uid,kind=g.kind,result=status,topic=g.topic,source=origin,concepts=new,revisions=revisions,refs=refs)

