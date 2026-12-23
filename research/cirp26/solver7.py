"""Independent Cholesky regression and block-tanh forward pass for E18."""
import math
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def fields(x,seq):
 u=list(x)
 for i,j in seq:u.append(math.tanh(u[i]-u[j]))
 return u
def fitted(m,seq,xs):
 x=[fields(r,seq) for r in m['x']];cols=list(zip(*x));p=len(cols);L=[[0.]*p for _ in cols]
 for i in range(p):
  for j in range(i+1):
   v=dot(cols[i],cols[j])+int(i==j)-dot(L[i][:j],L[j][:j])
   L[i][j]=math.sqrt(v) if i==j else v/L[j][j]
 heads=[]
 for y in zip(*m['y']):
  c=[];w=[0.]*p
  for i in range(p):c.append((dot(cols[i],y)-dot(c,L[i]))/L[i][i])
  for i in reversed(range(p)):w[i]=(c[i]-sum(L[j][i]*w[j] for j in range(i+1,p)))/L[i][i]
  heads.append(w)
 return [[dot(fields([(b-c)/s for b,c,s in zip(x,m['mu'],m['scale'])],seq),w) for w in heads] for x in xs]
