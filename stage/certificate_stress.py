"""Exact rational linear dynamics fixtures with known feasible or obstructed terminal targets."""
from fractions import Fraction as F
from pathlib import Path
import itertools,random,time,json
import pandas as pd
from exact_box import find,verify
OUT=Path(__file__).resolve().parent/'results'
def mv(A,v):return [sum((a*b for a,b in zip(r,v)),F(0)) for r in A]
def evolve(A,B,x,controls):
    for k in range(len(controls)//2):
        x=[a+b for a,b in zip(mv(A,x),mv(B,controls[2*k:2*k+2]))]
    return x
rng=random.Random(87711)
rows=[]; fixtures=[]
for n,H,rep in itertools.product([2,4,8],[2,4,8],range(6)):
    A=[[F(rng.randint(-2,2),16)+(F(1,2) if i==j else 0) for j in range(n)] for i in range(n)]
    B=[[F(rng.randint(-4,4),8) for j in range(2)] for i in range(n)]
    x0=[F(rng.randint(-4,4),4) for i in range(n)];d=2*H;lo=[-F(1)]*d;hi=[F(1)]*d
    offset=evolve(A,B,x0,[F(0)]*d)
    coeff=[]
    for j in range(d):
        ej=[F(0)]*d;ej[j]=F(1);res=evolve(A,B,x0,ej);coeff.append([a-b for a,b in zip(res,offset)])
    C=[list(x) for x in zip(*coeff)]
    # corner maximizes selected terminal state; verify actual propagation
    j=rep%n; corner=[F(1) if a>=0 else -F(1) for a in C[j]]
    maximum=evolve(A,B,x0,corner)[j]; min_corner=evolve(A,B,x0,[-a for a in corner])[j]
    assert maximum==offset[j]+sum(abs(x) for x in C[j])
    for case,gap in [('infeasible',F(1,4)),('near_infeasible',F(1,10**10)),('boundary_feasible',F(0)),('interior_feasible',-F(1,16))]:
        # all other terminal state inequalities wide enough to avoid hidden infeasibility
        terminal_lo=[offset[i]-sum(abs(x) for x in C[i])-1 for i in range(n)]
        terminal_hi=[offset[i]+sum(abs(x) for x in C[i])+1 for i in range(n)]
        terminal_lo[j]=maximum+gap
        AA=C+[[-a for a in r] for r in C]
        bb=[z-b for z,b in zip(terminal_hi,offset)]+[b-z for z,b in zip(terminal_lo,offset)]
        feasible=case.endswith('feasible') and 'infeasible' not in case
        terminal=evolve(A,B,x0,corner);primal=all(l<=z<=u for l,z,u in zip(terminal_lo,terminal,terminal_hi))
        assert primal==feasible
        # independent one-row algebraic witness derived from maximal reachable projection
        assert (terminal_lo[j]>maximum)==(not feasible)
        start=time.perf_counter();cert=find(AA,bb,lo,hi);sec=time.perf_counter()-start
        if cert.get('certified'):
            # directly check with independent rational arithmetic on augmented original rows
            extra=[];rhs=[]
            for k in range(d):
                ek=[F(i==k) for i in range(d)];extra.extend([ek,[-a for a in ek]]);rhs.extend([hi[k],-lo[k]])
            a2=AA+extra;b2=bb+rhs;w=list(map(F,cert['weights']))
            assert len(w)==len(b2) and all(z>=0 for z in w)
            coeff2=[sum(wi*ar[k] for wi,ar in zip(w,a2)) for k in range(d)]
            strict=-sum(abs(x) for x in coeff2)-sum(wi*bi for wi,bi in zip(w,b2))
            assert strict>0 and strict==F(cert['exact_gap']) and not feasible
        rows.append(dict(dimension=n,horizon=H,rep=rep,case=case,true_feasible=feasible,primal_verified=primal,certified=cert.get('certified',False),known_obstruction_gap=str(gap),exact_gap=cert.get('exact_gap',''),seconds=sec))
        fixtures.append(dict(dimension=n,horizon=H,rep=rep,case=case,A=[[str(x) for x in row] for row in A],B=[[str(x) for x in row] for row in B],x0=list(map(str,x0)),lower=list(map(str,terminal_lo)),upper=list(map(str,terminal_hi)),candidate=list(map(str,corner)),certificate=cert))
pd.DataFrame(rows).to_csv(OUT/'E7_certificate_stress.csv',index=False)
(OUT/'E7_rational_fixtures.json').write_text(json.dumps(fixtures))
print(pd.DataFrame(rows).groupby('case').certified.agg(['size','sum']),flush=True)
