"""Induce conditional reliability questions from precommitted errors only."""
from . import inquiry09 as iq
from .continuity import digest
from collections import defaultdict
from itertools import groupby

def record(state,action,group):
    # Labels are paired forecast comparisons from the same event. Never treat
    # a second order assessment as another independent source of evidence.
    if 'archive_id' not in action['actual']:return
    for v in group:
        if v.get('derived'):continue
        key=v['question'];x=action['changes'][key]
        gap=x['pooled_loss']-x['context_loss']
        if gap==0:continue
        state.setdefault('contrasts',{}).setdefault(key,[]).append(
            [v['next_id'],'context' if gap>0 else 'pool',action['uid']])

def discover(state,groups,current):
    patterns={}
    for base in current.values():
        if base['kind']!='REFLECT':continue
        pairs=state.get('contrasts',{}).get(base['question'],[])
        # A target exists only when BOTH methods have already lost on real events.
        if len({label for _,label,_ in pairs})<2:continue
        family=base['topic']
        data=groups[family]
        contexts={uid:x for uid,_,x in data[:base['n']]}
        train=[(uid,y,contexts[uid]) for uid,y,_ in pairs]
        context=data[base['n']][2]
        for f in sorted(context):
            if f==base['field']:continue
            pair=iq.conditional(train,context,f)
            if not pair:continue
            key=digest(['relative_errors',base['question'],f])
            pred=iq.predict(state,key,*pair,initial=[pair[0],pair[0]])
            if pred['bits']<=0:continue
            # Equivalent contrasts over the same source rows are not extra votes.
            signature=digest([family,pairs,pair])
            if signature in patterns:
                patterns[signature]['equivalent'].append([base['field'],f])
                continue
            patterns[signature]=dict(kind='REFLECT',topic=family,
                field=base['field']+' | '+f,scope='which predictor incurs less Brier loss in this context',
                base_field=base['field'],context_field=f,derived=base['question'],question=key,
                origin='contradictory_prior_errors',pred=pred,refs=[uid for _,_,uid in pairs],
                n=base['n'],next_id=base['next_id'],equivalent=[])
    return {digest([z['question'],z['next_id']]):z for z in patterns.values()}

def settle_group(group,y,uid):
    changes={a['question']:iq.settle(a['pred'],y,uid) for a in group if not a.get('derived')}
    for a in group:
        if not a.get('derived'):continue
        x=changes[a['derived']]
        if x['context_loss']==x['pooled_loss']:continue
        outcome='context' if x['context_loss']<x['pooled_loss'] else 'pool'
        changes[a['question']]=iq.settle(a['pred'],outcome,uid)
    return changes

