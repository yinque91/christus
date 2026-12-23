"""Ephemeral inquiry threads. A lookup can only read scalar receipt fields."""
from collections import Counter
import json
from .reflection import Reflection


class Inquiry(Reflection):
    def __init__(self, subject, episodes, generate):
        super().__init__(subject, episodes)
        self.generate=generate
        self.thread=0
        self.turns=[]

    def lookup(self, query):
        stream=query["stream"]
        rows=self.archive[stream]
        where=query["where"]
        group=query["group"]
        keys={k for _,row in rows for k in row}
        def resolve(field):
            if field in keys:
                return field
            if isinstance(field,str):
                matches=[k for k in keys if "".join(k.split())=="".join(field.split())]
                if len(matches)==1:
                    return matches[0]
            raise ValueError(f"unknown field {field!r}; available: {sorted(keys)}")
        if not isinstance(where,dict):
            raise ValueError("where must be an object")
        group=resolve(group)
        resolved={resolve(k):v for k,v in where.items()}
        if len(resolved)!=len(where):
            raise ValueError("duplicate filter field")
        where=resolved
        matches=[(ref,row) for ref,row in rows if all(k in row and row[k]==v for k,v in where.items())]
        counts=Counter(json.dumps(row[group],ensure_ascii=False) for _,row in matches if group in row)
        return dict(n=len(matches),counts=dict(counts),examples=[ref for ref,_ in matches[:3]],
                    resolved=dict(stream=stream,where=where,group=group))

    def tick(self):
        primitive=self.policy.idle_proposal(self.gate)
        log=dict(primitive=primitive,phase="silent")
        if primitive!="interact" or not self.archive:
            return log
        if not self.turns:
            self.thread+=1
            names=sorted(self.archive)
            stream=names[int(self.retrieval.integers(len(names)))]
            rows=self.archive[stream]
            i=int(self.retrieval.integers(len(rows)))
            self.context=dict(stream=stream,receipts=[(ref,dict(f)) for ref,f in rows[max(0,i-1):i+2]],
                              schema={k:sorted(set().union(*(r.keys() for _,r in v))) for k,v in self.archive.items()})
        packet=dict(context=self.context,history=list(self.turns))
        raw=self.generate(packet)
        log.update(thread=self.thread,turn=len(self.turns)+1,input=packet,raw=raw)
        try:
            msg=json.loads(raw)
            if not isinstance(msg,dict) or not all(isinstance(msg[k],str) for k in ("question","note","voice")):
                raise ValueError("expected text fields")
            if not isinstance(msg["end"],bool):
                raise ValueError("expected boolean end")
            log.update(phase="inquiry",message=msg)
            result=None
            if msg["lookup"] is not None:
                try:
                    result=self.lookup(msg["lookup"])
                except (KeyError,ValueError,TypeError) as exc:
                    result=dict(error=str(exc))
            log["lookup_result"]=result
            self.turns.append(dict(message=msg,result=result))
            if msg["end"]:
                self.turns=[]
        except (ValueError,KeyError,TypeError) as exc:
            log.update(phase="invalid",error=str(exc))
        return log
