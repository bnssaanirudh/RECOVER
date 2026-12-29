"""Exact-rational checker of a numerical dual candidate for a bounded linear model.

Model: A x <= b and l <= x <= u, with finite rational box. All source
numbers are integers, Fractions, or decimal strings. Binary float values
are rejected at the model boundary to avoid silent coefficient changes.
A successful certificate applies ONLY to that exact model.
"""
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog

def rat(x):
    if isinstance(x,(float,np.floating)):
        raise TypeError('model coefficients must be explicit rational values')
    return F(x)

def verify(A,b,l,u,weights):
    A=[[rat(v) for v in row] for row in A];b=list(map(rat,b));l=list(map(rat,l));u=list(map(rat,u));w=list(map(rat,weights))
    n=len(l); m=len(b)
    if not n or not m or len(u)!=n or len(A)!=m or any(len(row)!=n for row in A) or len(w)!=m:
        raise ValueError('invalid dimensions')
    if any(a>z for a,z in zip(l,u)) or any(x<0 for x in w):
        return dict(certified=False,reason='invalid box or negative multiplier')
    c=[sum((w[i]*A[i][j] for i in range(m)),F(0)) for j in range(n)]
    rhs=sum((x*y for x,y in zip(w,b)),F(0))
    lower=sum((v*(l[j] if v>=0 else u[j]) for j,v in enumerate(c)),F(0))
    gap=lower-rhs
    return dict(certified=gap>0,exact_gap=str(gap),weights=[str(x) for x in w],reason='strict contradiction' if gap>0 else 'no strict contradiction')

def find(A,b,l,u):
    # Add box rows to dual candidate search. The verifier still checks the
    # original explicit box, so any residual is accounted for exactly.
    n=len(l)
    AA=[list(row) for row in A];bb=list(b)
    for j in range(n):
        e=[0]*n;e[j]=1;AA.append(e);bb.append(u[j])
        e=[0]*n;e[j]=-1;AA.append(e);bb.append(-rat(l[j]))
    af=np.array([[float(rat(v)) for v in row] for row in AA]);bf=np.array([float(rat(v)) for v in bb])
    m=len(bb)
    opt=linprog(bf,A_eq=np.vstack([af.T,np.ones(m)]),b_eq=np.r_[np.zeros(n),1.],bounds=(0,None),method='highs')
    if not opt.success:return dict(certified=False,reason='numerical dual unresolved')
    # Numerically proposed weights become explicit decimal rationals.
    # Verification below is exact and does not trust solver status.
    w=[str(max(0.,float(v))) for v in opt.x]
    result=verify(AA,bb,l,u,w)
    result['scope']='exact supplied bounded linear model only'
    return result
