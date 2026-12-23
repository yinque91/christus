"""Versioned evidence, never an authority for world truth or a messaging API."""
import time,json

def add(state,index,kind,text,domain,partner,source,stamp=None):
    mem=state.world_state["practice03"]
    if source not in ("human_taught","subject_inferred","llm_suggested"):
        raise ValueError(source)
    if kind not in ("name","correction","explanation","commitment","observed_fulfilment","conflict","repair","request"):
        raise ValueError(kind)
    anchor=next((r for r in mem["rows"] if r["observation"]["id"]==index or r["uid"]==index),None)
    if anchor is None:
        anchor=next(r for r in state.world_state.get("self_discovery",{}).get("rows",[]) if r["uid"]==index)
    history=state.self_state.setdefault("collaboration03",[])
    if source=="human_taught" and partner and kind in ("commitment","observed_fulfilment","conflict","repair"):
        journal=state.self_state.setdefault("social_evidence_sd",{}).setdefault(partner,{}).setdefault(domain,[])
        journal.append(dict(seq=len(history),origin="human_report",anchor=anchor["uid"],kind=kind,
            verified=False,prior=[h["seq"] for h in journal[-3:]],trust=None))
    event=dict(seq=len(history),anchor=anchor["uid"],time=stamp or time.time(),kind=kind,text=text,
               domain=domain,partner=partner,source=source)
    event["supersedes"]=next((h["seq"] for h in reversed(history) if h["anchor"]==event["anchor"] and h["domain"]==domain and h["kind"] in ("name","correction")),None) if kind=="correction" else None
    history.append(event)
    relation=state.self_state.setdefault("social_domains03",{}).setdefault(partner,{}).setdefault(domain,{})
    relation.setdefault(kind,[]).append(event["seq"])
    study=state.world_state.get("self_discovery")
    if study and source=="human_taught" and kind in ("name","correction"):
        for e in study["rows"]:
            if e["uid"]==event["anchor"]:
                for concept in e["invoked"][e["axis"]:e["axis"]+1]:
                    study["language"][concept]=dict(text=text,origin=source,example=e["uid"],seq=event["seq"])
    return event

def cues(state):
    result={}
    for event in state.self_state.get("collaboration03",[]):
        if event["kind"] in ("name","correction") and event["source"]=="human_taught":
            result[event["anchor"]]=event["text"]
    return result

def expression(state):
    bank=state.world_state["practice03"]
    item=bank["last"]
    named=cues(state)
    tokens=[]
    for k,ids in bank["motifs"].items():
        if item["uid"] in ids and "&" in k:
            tokens.append((len(ids),k,ids))
    if not tokens:return dict(claim=str(item["out"]),reference=item["uid"],source="action_grounded")
    size,key,ids=min(tokens)
    labels=sorted(set(named[x] for x in ids if x in named))
    return dict(claim=json.dumps(dict(domain="local_table",hypothesis=key,examples=size,
        observed=item["out"],names=labels,uncertain=True),ensure_ascii=False),reference=item["uid"],source="subject_inferred")


def lexical_attention(study,leaves,obs,force):
    from .discover_sd import features
    import numpy as np
    x,keys=features(np.array([[force]+obs]))
    values=dict(zip(keys,x[0]))
    focus=set()
    for key,cue in study.get("language",{}).items():
        if cue.get("origin")!="human_taught":continue
        definition=study["concepts"].get(key,{}).get("definition")
        if not definition:continue
        if all((values[term]<=cut)==(op=="<=") for term,op,cut in definition["path"]):
            focus.add(definition["axis"])
    return focus
