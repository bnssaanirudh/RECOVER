"""Check all retained rational fixtures from exact rational inputs."""
from pathlib import Path
import json, sys
from fractions import Fraction as F
P=Path(__file__).resolve().parent; R=P.parent
sys.path.insert(0,str(R/'stage'))
from exact_box import verify
d=json.loads((R/'stage/results/E7_rational_fixtures.json').read_text())
def mv(A,x): return [sum(a*b for a,b in zip(row,x)) for row in A]
def evolve(A,B,x,u):
    for t in range(len(u)//2): x=[a+b for a,b in zip(mv(A,x),mv(B,u[2*t:2*t+2]))]
    return x
nfeas=ncert=0
for r in d:
    A=[[F(x) for x in z] for z in r['A']]; B=[[F(x) for x in z] for z in r['B']]; x0=list(map(F,r['x0'])); u=list(map(F,r['candidate'])); lo=list(map(F,r['lower'])); hi=list(map(F,r['upper']))
    terminal=evolve(A,B,x0,u); primal=all(l<=x<=h for l,x,h in zip(lo,terminal,hi))
    if primal:
        assert not r['certificate']['certified']; nfeas+=1; continue
    offset=evolve(A,B,x0,[F(0)]*len(u)); cols=[]
    for j in range(len(u)):
        q=[F(i==j) for i in range(len(u))]; z=evolve(A,B,x0,q); cols.append([a-b for a,b in zip(z,offset)])
    C=list(map(list,zip(*cols))); AA=C+[[-a for a in v] for v in C]; bb=[h-x for h,x in zip(hi,offset)]+[x-l for l,x in zip(lo,offset)]
    cert=r['certificate']; dimen=len(u); extra=[]; rhs=[]
    for j in range(dimen):
        e=[F(i==j) for i in range(dimen)]; extra.extend([e,[-x for x in e]]); rhs.extend([F(1),F(1)])
    result=verify(AA+extra,bb+rhs,[-F(1)]*dimen,[F(1)]*dimen,cert['weights'])
    assert result['certified'] and F(result['exact_gap'])==F(cert['exact_gap']); ncert+=1
assert nfeas==ncert==108
print(f'Exact retained fixtures independently reconstructed: {nfeas} primal witnesses, {ncert} strict certificates.')
