"""Generate, retain or reject bounded numeric revisions from factual prediction failures."""
import numpy as np
from .discovery06 import public,QUERIES,Research,record
from .table03 import ACTIONS

names=["x","gap","margin","r","depth","screen_offset","drift","width","probe_force","query_force"]+[
    w+str(j) for w in ["probe","forecast"] for j in range(5)]

def basis(x):
    # Ratios are signed with a floor at near-zero denominators.
    vals=[x[:,j] for j in range(len(names))]
    labels=names.copy()
    for i,a in enumerate(names):
        for j,b in enumerate(names[:i]):
            u,v=x[:,i],x[:,j]
            vals.extend([u-v,u+v,u*v,u/np.maximum(abs(v),1e-5),v/np.maximum(abs(u),1e-5)])
            labels.extend([a+"-"+b,a+"+"+b,a+"*"+b,a+"/abs("+b+")",b+"/abs("+a+")"])
    return np.array(vals).T,labels

def grow(x,y,labels,depth):
    med=float(np.median(y))
    if depth==0 or len(y)<24 or y.min()==y.max():return med
    # Find a test that improves absolute error. Median leaves for each split.
    best=float(abs(y-med).sum())
    split=None
    for q in [.1,.25,.5,.75,.9]:
        cut=np.quantile(x,q,axis=0)
        mask=x<=cut
        valid=np.nonzero((mask.sum(0)>=10)&(mask.sum(0)<=len(y)-10))[0]
        if not len(valid):continue
        l=mask[:,valid]
        idx=np.argsort(y)
        def deviations(m):
            rank=(m.sum(0)+1)//2
            center=y[idx[(m[idx].cumsum(0)>=rank).argmax(0)]]
            return (m*abs(y[:,None]-center)).sum(0)
        err=deviations(l)+deviations(~l)
        k=int(err.argmin())
        if err[k]<best-1e-8:
            best=err[k]
            split=int(valid[k]),float(cut[valid[k]]),l[:,k]
    if split is None:return med
    j,c,m=split
    return dict(j=j,formula=labels[j],cut=c,left=grow(x[m],y[m],labels,depth-1),
                right=grow(x[~m],y[~m],labels,depth-1))

def apply(tree,row):
    while isinstance(tree,dict):tree=tree["left"] if row[tree["j"]]<=tree["cut"] else tree["right"]
    return tree

def vector(o,j,p,q,b):
    return public(o)+[ACTIONS[j],q]+list(p)+list(b)

def propose(mem,rows):
    actual={r["uid"]:r["observation"] for r in rows}
    errors=[]
    samples=[]
    for r in mem["receipts"][:256]:
        i=r["q"]
        errors.append(abs(np.subtract(r["truth"][i],r["posterior"][i])))
        for q,b,y in zip(QUERIES,r["posterior"],r["truth"]):
            samples.append((vector(actual[r["uid"]],r["j"],r["probe"],q,b),y))
    n=160*len(QUERIES)
    risk=np.mean(errors[:160],0)
    axis=int(risk.argmax())
    x,labels=basis(np.array([v for v,_ in samples]))
    y=np.array([y[axis] for _,y in samples])
    base=x[:,15+axis]
    scores={"identity":float(abs(y[n:]-base[n:]).mean())}
    designs={}
    for width in [len(names),len(labels)]:
        tree=grow(x[:n,:width],y[:n],labels[:width],5)
        designs[str(width)]=tree
        scores[str(width)]=float(abs(y[n:]-np.array([apply(tree,row) for row in x[n:]])).mean())
    return dict(axis=axis,risk=risk.tolist(),designs=designs,scores=scores,chosen=min(scores,key=scores.get),
                source=[r["uid"] for r in mem["receipts"][:256]])

def interpolate(pred,q):
    return [float(np.interp(q,QUERIES,col)) for col in np.array(pred).T]

def revise(design,obs,j,p,q,base):
    out=base.copy()
    if design["chosen"]!="identity":
        row,_=basis(np.array([vector(obs,j,p,q,base)]))
        out[design["axis"]]=apply(design["designs"][design["chosen"]],row[0])
    return out

class Transfer(Research):
    def revision(self,j,y):
        b=interpolate(self.infer(j,y),self.force)
        return dict(original=b,revised=revise(self.design,self.obs,j,y,self.force,b))
    def revise(self,uid,obs,a,y):
        assert self.obs==obs and a==ACTIONS[self.j]
        v=self.revision(self.j,y)
        self.packet=dict(uid=uid,j=self.j,force=self.force,probe=y,**v)
        record(self.root,"events",phase="update",**self.packet)
        return self.packet
