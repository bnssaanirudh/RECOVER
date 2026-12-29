# Exact rational bounded bilinear fixture. Separate from TEP: no physical meaning.
from fractions import Fraction as Fq
from scipy.optimize import linprog
def Q(v):
    if isinstance(v,(float,np.floating)):raise TypeError('Use rational strings or integers')
    return Fq(v)
def verify_dual(A,b,l,u,w):
    w=list(map(Q,w))
    if len(w)!=len(b) or any(x<0 for x in w) or any(x>y for x,y in zip(l,u)):return False,Fq(0)
    c=[sum((w[i]*A[i][j] for i in range(len(b))),Fq(0)) for j in range(len(l))]
    gap=sum((v*(l[j] if v>=0 else u[j]) for j,v in enumerate(c)),Fq(0))-sum((w[i]*b[i] for i in range(len(b))),Fq(0))
    return gap>0,gap
def dual_candidate(A,b,l,u):
    # Find a dual combination on the explicit model rows and bounds. Numerical solve is a proposal only.
    aa=np.asarray(A,float);bb=np.asarray(b,float)
    opt=linprog(bb,A_eq=np.vstack([aa.T,np.ones(len(b))]),b_eq=np.r_[np.zeros(len(l)),1.],bounds=(0,None),method='highs')
    if not opt.success:return None
    return [str(max(0.,float(x))) for x in opt.x]
# scalar bilinear fixture: x[t+1] = .8*x[t]+.6*u[t]+.1*x[t]*u[t]+drift+w[t].
# x in [-2,2], u in [-1,1], |du| <= .5; target |x|<=.25 at t>=3 through t=4.
# w in [-.02,.02]. LP outer allows any w. A certificate excludes even favorable allowed w.
# An exact witness uses w=0 only, so is deterministic model witness, not robust.
H=4;DL=3
def model(x0,drift):
    x0,drift=Q(x0),Q(drift)
    # variables X[0..H], U[0..H-1], Z=X*U, W[0..H-1]
    n=1+4*H
    ix=lambda t:t;iu=lambda t:H+1+t;iz=lambda t:2*H+1+t;iw=lambda t:3*H+1+t
    l=[Q(-2)]*(H+1)+[Q(-1)]*H+[Q(-2)]*H+[Q('-.02')]*H
    u=[Q(2)]*(H+1)+[Q(1)]*H+[Q(2)]*H+[Q('.02')]*H
    A=[];b=[]
    def add(co,rhs):
        row=[Q(0)]*n
        for j,v in co.items():row[j]+=Q(v)
        A.append(row);b.append(Q(rhs))
    def eq(co,rhs):
        add(co,rhs);add({j:-Q(v) for j,v in co.items()},-Q(rhs))
    for j in range(n):add({j:1},u[j]);add({j:-1},-l[j])
    eq({ix(0):1},x0)
    for t in range(H):
        # McCormick product envelope for x∈[-2,2], u∈[-1,1].
        for xl,ul,upper in [(-2,-1,False),(2,1,False),(2,-1,True),(-2,1,True)]:
            # lower: z >= xl*u+ul*x-xl*ul; upper: z <= xl*u+ul*x-xl*ul.
            if upper:add({iz(t):1,iu(t):-xl,ix(t):-ul},-xl*ul)
            else:add({iz(t):-1,iu(t):xl,ix(t):ul},xl*ul)
        eq({ix(t+1):1,ix(t):'-.8',iu(t):'-.6',iz(t):'-.1',iw(t):-1},drift)
        if t==0: add({iu(t):1},'.5');add({iu(t):-1},'.5')
        else:add({iu(t):1,iu(t-1):-1},'.5');add({iu(t):-1,iu(t-1):1},'.5')
    for t in range(DL,H+1):add({ix(t):1},'.25');add({ix(t):-1},'.25')
    return A,b,l,u
def exact_witness(x0,drift):
    for seq in itertools.product([Q(-1),Q('-.5'),Q(0),Q('.5'),Q(1)],repeat=H):
        if any(abs(b-a)>Q('.5') for a,b in zip((Q(0),)+seq,seq)):continue
        x=Q(x0);xs=[x]
        for u in seq:
            x=Q('.8')*x+Q('.6')*u+Q('.1')*x*u+Q(drift);xs.append(x)
        if all(abs(x)<=2 for x in xs) and all(abs(x)<=Q('.25') for x in xs[DL:]):
            return {'u':[str(u) for u in seq],'x':[str(x) for x in xs]}
    return None
def check_witness(x0,drift,w):
    seq=list(map(Q,w['u']));x=Q(x0);xs=[x]
    if len(seq)!=H or any(abs(v)>1 for v in seq) or any(abs(b-a)>Q('.5') for a,b in zip((Q(0),)+tuple(seq),seq)):return False
    for u in seq:
        x=Q('.8')*x+Q('.6')*u+Q('.1')*x*u+Q(drift);xs.append(x)
    return xs==list(map(Q,w['x'])) and all(abs(x)<=2 for x in xs) and all(abs(x)<=Q('.25') for x in xs[DL:])
certs=[];ct=[]
for x0,drift in itertools.product(['-1.5','-.75','0','.75','1.5'],['0','.2','.6','1.0','1.4']):
    A0,b0,l0,u0=model(x0,drift);w=dual_candidate(A0,b0,l0,u0)
    proved,gap=verify_dual(A0,b0,l0,u0,w) if w is not None else (False,Q(0))
    witness=exact_witness(x0,drift)
    if witness:
        assert check_witness(x0,drift,witness)
        # An exact trajectory must embed in the relaxation with exact products.
        xx=list(map(Q,witness['x']));uu=list(map(Q,witness['u']))
        embed=xx+uu+[xx[t]*uu[t] for t in range(H)]+[Q(0)]*H
        assert all(sum(a*v for a,v in zip(row,embed))<=rhs for row,rhs in zip(A0,b0))
        assert all(lo<=v<=hi for v,lo,hi in zip(embed,l0,u0))
    assert not(proved and witness),'certificate/witness contradiction'
    label='model_obstructed' if proved else ('deterministic_witness' if witness else 'unresolved')
    certs.append(dict(x0=x0,drift=drift,label=label,dual_weights=w if proved else None,gap=str(gap) if proved else None,witness=witness))
    ct.append(dict(x0=x0,drift=drift,label=label))
assert any(x['label']=='model_obstructed' for x in ct) and any(x['label']=='deterministic_witness' for x in ct)
# Independent recheck of stored records from rational parameters, not solver statuses.
for c in certs:
    if c['label']=='model_obstructed':
        a,b,l,u=model(c['x0'],c['drift']);ok,g=verify_dual(a,b,l,u,c['dual_weights']);assert ok and str(g)==c['gap']
        assert not verify_dual(a,b,l,u,['0']*len(b))[0]
    elif c['label']=='deterministic_witness':assert check_witness(c['x0'],c['drift'],c['witness'])
atomic_json(ROOT/'exact_fixture_certificates.json',certs);atomic_csv(ROOT/'exact_fixture_results.csv',pd.DataFrame(ct))
print(pd.DataFrame(ct).label.value_counts().to_string())
print('All exact rational witnesses and certificates replayed. No TEP certificate claimed.')
