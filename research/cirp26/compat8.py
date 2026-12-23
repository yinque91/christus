"""Versioned, lossless view separating optional diagnostic payload from behavioral data."""
from inherit8 import behavior
def unpack(record):
 core,extra=behavior(record)
 return core,dict(present='cuts' in record,data=extra)
def pack(core,extra):
 if 'cuts' in core:raise ValueError('diagnostic in behavioral view')
 return {**core,**({'cuts':extra['data']} if extra['present'] else {})}
def matched(a,b):
 if len(a)!=len(b):return False
 return all(unpack(u)[0]==unpack(v)[0] for u,v in zip(a,b))

