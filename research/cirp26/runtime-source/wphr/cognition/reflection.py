"""Short-lived conditional reasoning over immutable, ordered episode receipts."""
from collections import Counter
from copy import deepcopy
from types import MappingProxyType
import numpy as np


class Reflection:
    def __init__(self, subject, episodes):
        self.policy = subject.registry.get("practice")
        self.gate = deepcopy(subject.rng)
        self.retrieval = np.random.default_rng(self.gate.bit_generator.jumped())
        self.archive = {}
        for name, rows in episodes.items():
            # Receipt values must be scalar facts, and IDs stable within a stream.
            records = []
            seen = set()
            for ref, fields in rows:
                if ref in seen or any(not isinstance(v,(str,int,float,bool)) for v in fields.values()):
                    raise ValueError("expected unique receipts with scalar observations")
                seen.add(ref)
                records.append((ref,MappingProxyType(dict(fields))))
            if len(records)>=4:
                self.archive[name]=tuple(records)
        self.pending = None

    def tick(self):
        primitive = self.policy.idle_proposal(self.gate)
        if primitive != "interact" or not self.archive:
            return dict(primitive=primitive,phase="silent")
        if self.pending is None:
            names=sorted(self.archive)
            name=names[int(self.retrieval.integers(len(names)))]
            records=self.archive[name]
            ref,facts=records[int(self.retrieval.integers(len(records)//2))]
            if len(facts)<3:
                return dict(primitive=primitive,phase="silent")
            a,b,y=self.retrieval.choice(sorted(facts),3,replace=False).tolist()
            self.pending=dict(stream=name,origin=ref,hypotheses=[[a,facts[a]],[b,facts[b]]],
                              consequence=[y,facts[y]])
            return dict(primitive=primitive,phase="propose",**deepcopy(self.pending))
        thought=self.pending
        records=self.archive[thought["stream"]]
        y,value=thought["consequence"]
        if "review" not in thought:
            # Competing conditions are checked on the later half only.
            later=records[len(records)//2:]
            evidence=[]
            for field,wanted in thought["hypotheses"]:
                hits,misses=[],[]
                for ref,facts in later:
                    if field in facts and facts[field]==wanted and y in facts:
                        (hits if facts[y]==value else misses).append(ref)
                evidence.append(dict(matches=len(hits),exceptions=len(misses),
                                     example=next(iter(hits),None),counterexample=next(iter(misses),None)))
            population=Counter(facts[y] for _,facts in later if y in facts)
            thought["review"]=evidence
            thought["base"]=[population[value],sum(population.values())]
            return dict(primitive=primitive,phase="challenge",**deepcopy(thought))
        # Only express a qualified recollection when the condition beats both the
        # unconditional rate and its rival, with at least two confirming witnesses.
        base,total=thought["base"]
        rates=[(r["matches"]+1)/(r["matches"]+r["exceptions"]+2) for r in thought["review"]]
        best=int(np.argmax(rates))
        r=thought["review"][best]
        keep=(rates[best]>max(rates[1-best],(base+1)/(total+2)) and r["matches"]>=2)
        self.pending=None
        out=dict(primitive=primitive,phase="express" if keep else "drop",**deepcopy(thought))
        if keep:
            field,wanted=thought["hypotheses"][best]
            out.update(selected=best,text=f"在 {thought['stream']} 的后段记录中，{field}={wanted} 时，"
                       f"{y}={value} 出现 {r['matches']} 次，例外 {r['exceptions']} 次。")
        return out
