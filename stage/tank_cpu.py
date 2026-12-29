"""Independent Johansson-topology simulation sensitivity panel, CPU only.
New cohort and protocol, not a reproduction of the inaccessible previous tank archive.
All parameters randomized in declared ranges; no physical process validation.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import time,itertools,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.linalg import solve_discrete_are,expm
from scipy.integrate import solve_ivp
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
OUT=Path(__file__).resolve().parent/'results'
SEED=20261229
POL=['hold','P_slow','PI_slow','PI_mid','PI_fast','PI_aggressive','decoupled_PI','LQI_light','LQI_fast']
N=len(POL); DT=1.; CTRL=5; H=480
rng=np.random.default_rng(SEED)
def family():
    # Four tank mass balances, standard topology, units cm, s, volts.
    # Training/dev and interpolation test share valve range; extrapolation test changes it.
    A=np.array([28,32,28,32])*rng.uniform(.85,1.15,(48,4))
    a=np.array([.071,.057,.071,.057])*rng.uniform(.85,1.15,(48,4))
    k=np.array([3.33,3.35])*rng.uniform(.9,1.1,(48,2))
    g=rng.uniform(.62,.80,(48,2));g[40:]=rng.uniform(.30,.46,(8,2))
    u=rng.uniform(2.6,3.3,(48,2));q=k*u
    inflow=np.c_[g[:,0]*q[:,0]+(1-g[:,1])*q[:,1],g[:,1]*q[:,1]+(1-g[:,0])*q[:,0],(1-g[:,1])*q[:,1],(1-g[:,0])*q[:,0]]
    ref=(inflow/a)**2/(2*981)
    assert (ref>0).all() and (ref<30).all()
    return A,a,k,g,u,ref
A,a,k,g,U,R=family()
def rhs(h,u,f,eff):
    # f selects family; eff is actuator effectiveness (true fault, controller blind)
    q=u*k[f]*eff
    o=a[f]*np.sqrt(2*981*np.maximum(h,0))
    inflow=np.stack([g[f,0]*q[:,0]+o[:,2],g[f,1]*q[:,1]+o[:,3],(1-g[f,1])*q[:,1],(1-g[f,0])*q[:,0]],1)
    return (inflow-o)/A[f]
def rk4(h,u,f,e,dt):
    k1=rhs(h,u,f,e);k2=rhs(h+dt*k1/2,u,f,e);k3=rhs(h+dt*k2/2,u,f,e);k4=rhs(h+dt*k3,u,f,e)
    return h+dt*(k1+2*k2+2*k3+k4)/6
# design gains from nominal dynamics, not fault information; each known family nominal model.
KK=np.zeros((48,2,2,6)); DEC=np.empty((48,2,2))
for j in range(48):
    f=np.array([j]); h=R[j:j+1];u=U[j:j+1];e=np.ones((1,2));d=1e-5
    F=np.column_stack([(rhs(h+np.eye(4)[i]*d,u,f,e)-rhs(h-np.eye(4)[i]*d,u,f,e))[0]/(2*d) for i in range(4)])
    B=np.column_stack([(rhs(h,u+np.eye(2)[i]*d,f,e)-rhs(h,u-np.eye(2)[i]*d,f,e))[0]/(2*d) for i in range(2)])
    G=-np.linalg.solve(F,B);DEC[j]=np.linalg.pinv(G[:2],rcond=.1)
    # exact ZOH discretization of nominal linearization with integrated lower-level tracking error
    Fa=np.zeros((6,6));Fa[:4,:4]=F;Fa[4:,:2]=np.eye(2);Ba=np.r_[B,np.zeros((2,2))]
    aug=np.zeros((8,8));aug[:6,:6]=Fa;aug[:6,6:]=Ba
    dsc=expm(aug*CTRL);Ad=dsc[:6,:6];Bd=dsc[:6,6:]
    for l,rw in enumerate([6,.7]):
        Q=np.diag([1,1,.1,.1,.001,.001]); S=solve_discrete_are(Ad,Bd,Q,rw*np.eye(2));KK[j,l]=np.linalg.solve(rw*np.eye(2)+Bd.T@S@Bd,Bd.T@S@Ad)
# Independent pre-anchor nominal inputs, fault histories; all families crossed with fault conditions.
sc=pd.DataFrame(list(itertools.product(range(48),[.75,.55,.35],[0,1,2],[60,120])),columns=['family','efficiency','fault','duration'])
F=sc.family.to_numpy();eff=np.ones((len(sc),2));fault=sc.fault.to_numpy();s=sc.efficiency.to_numpy()
eff[:,0]=np.where(fault!=1,s,1);eff[:,1]=np.where(fault!=0,s,1)
# keep identical observation window length across all anchor durations
h=R[F].copy();pre=np.empty((len(sc),25,4));pre[:,0]=h
for t in range(1,121):
    active=t>120-sc.duration.to_numpy()
    h=rk4(h,U[F],F,np.where(active[:,None],eff,1),1)
    if t%5==0:pre[:,t//5]=h
anchor=h.copy()
assert np.allclose(rhs(R,U,np.arange(48),np.ones((48,2))),0,atol=1e-10)
# train/dev/test groups predetermined; all model/portfolio fitting train, dev only.
sc['split']=np.select([F<24,F<32,F<40],['train','dev','test_interpolation'],'test_shift')
sc['anchor']=np.arange(len(sc));sc.to_csv(OUT/'tank_anchors.csv',index=False)
np.savez_compressed(OUT/'tank_parameters.npz',A=A,a=a,k=k,g=g,U=U,R=R,pre=pre,eff=eff)
# Control action updated every five seconds. Input clipping with shared anti-windup cap; no physical safety claims.
def action(h,z,f,p):
    err=h-R[f];y=err[:,:2];z=np.clip(z+CTRL*y,-500,500)
    u=U[f].copy()
    kp=np.array([0,.15,.22,.45,.8,1.4,0,0,0])[p];ki=np.array([0,0,.006,.02,.05,.10,0,0,0])[p]
    u-=kp[:,None]*y+ki[:,None]*z
    i=p==6
    u[i]=U[f[i]]-np.einsum('nij,nj->ni',DEC[f[i]],2*y[i]+.09*z[i])
    for l in [0,1]:
        i=p==7+l
        u[i]=U[f[i]]-np.einsum('nij,nj->ni',KK[f[i],l],np.c_[err[i],z[i]])
    return np.clip(u,0,10),z
def simulate(ids,modes,policies,dt=1.,solver=None,noise=0.,miss=0.,outage=False,seed=1):
    f=F[ids];h=anchor[ids].copy();e=np.where(modes[:,None],eff[ids],1.);p=np.asarray(policies)
    z=np.zeros((len(ids),2));hold=h.copy();valid=np.isfinite(h).all(1)&(h>=.05).all(1)&(h<=30).all(1)
    traj=np.empty((len(ids),H//CTRL+1,4),dtype=np.float32);traj[:,0]=h
    controls=np.empty((len(ids),H//CTRL,2),dtype=np.float32)
    gen=np.random.default_rng(seed)
    _, group=np.unique(np.c_[ids,modes.astype(int)],axis=0,return_inverse=True)
    ng=int(group.max())+1
    for step in range(H//CTRL):
        obs=h+gen.normal(0,noise,(ng,4))[group]
        missing=gen.random((ng,4))[group]<miss
        if outage and 15<=step<27:missing[:,0]=True
        obs=np.where(missing,hold,obs);hold=obs.copy()
        u,z=action(obs,z,f,p);controls[:,step]=u
        if solver is None:
            for _ in range(round(CTRL/dt)):
                h=rk4(h,u,f,e,dt);valid&=np.isfinite(h).all(1)&(h>=.05).all(1)&(h<=30).all(1)
        else:
            assert len(ids)==1
            sol=solve_ivp(lambda t,v:rhs(v[None,:],u,f,e)[0],(0,CTRL),h[0],method=solver,rtol=1e-9,atol=1e-10,dense_output=True,max_step=1.)
            assert sol.success
            q=sol.sol(np.linspace(0,CTRL,6));valid&=np.isfinite(q).all()&(q>=.05).all()&(q<=30).all()
            h=sol.y[:,-1][None,:]
        traj[:,step+1]=h
    return traj,valid,controls
def labels(traj,valid,ids,tol=0.7,dwell=30,horizon=240):
    er=np.max(np.abs(traj[:,:,:2]-R[F[ids],None,:2]),axis=2)
    eligible=er[:,0]>tol
    # physical target on lower-output levels only; safety sampled across full 480s (conservative for shorter horizons)
    end=horizon//CTRL; start=end-dwell//CTRL
    target=(er[:,start:end+1]<=tol).all(1)
    return eligible,valid&target&eligible
def all_ids(index):
    return np.repeat(index,2*N),np.tile(np.repeat([False,True],N),len(index)),np.tile(np.arange(N),len(index)*2)
def feature(history,ids):
    err=history-R[F[ids],None,:];return np.c_[err[:,-1],err.mean(1),err.std(1),err[:,-1]-err[:,0],g[F[ids]],R[F[ids]]]
def selector_eval(labels3,eligible2,features,sc,feat_override=None):
    # conditional persistence mode explicitly furnished to each mode-specific selector.
    models=[]; probs=np.zeros_like(labels3,dtype=float); fixed={}
    train=sc.split.to_numpy()=='train';dev=sc.split.to_numpy()=='dev'
    for mode in [0,1]:
        mask=train&eligible2[:,mode];dmask=dev&eligible2[:,mode]
        mlist=[]
        for p in range(N):
            yy=labels3[mask,mode,p]
            if len(np.unique(yy))<2:
                model=float(yy.mean()) if len(yy) else 0.
                probs[:,mode,p]=model
            else:
                model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,C=.3)).fit(features[mask],yy)
                probs[:,mode,p]=model.predict_proba(features if feat_override is None else feat_override)[:,1]
            mlist.append(model)
        models.append(mlist)
        # greedy coverage on dev groups, deterministic ties by policy order, no test outcomes
        chosen=[];remain=np.ones(dmask.sum(),bool)
        for b in range(N):
            gains=[(labels3[dmask,mode,p]&remain).sum() if p not in chosen else -1 for p in range(N)]
            p=int(np.argmax(gains));chosen.append(p);remain&=~labels3[dmask,mode,p]
        fixed[mode]=chosen
    return probs,fixed
def policy_metrics(y,elig,prob,fixed,tag):
    rows=[];details=[]
    for mode in [0,1]:
        order=np.argsort(-prob[:,mode],axis=1,kind='stable')
        for budget in [1,2,4,8,N]:
            picks={'dev_greedy':np.tile(fixed[mode][:budget],(len(sc),1)),'logistic':order[:,:budget]}
            # random score is exact expectation under uniform no-replacement policy ordering (not additional queries)
            import math
            successes=y[:,mode].sum(1)
            rand=np.array([1-(math.comb(N-int(q),budget)/math.comb(N,budget) if N-int(q)>=budget else 0) for q in successes])
            outcomes={m:np.take_along_axis(y[:,mode],p,axis=1).any(1).astype(float) for m,p in picks.items()}
            outcomes['random_expected']=rand;outcomes['finite_pool_oracle']=y[:,mode].any(1).astype(float)
            for split in ['test_interpolation','test_shift']:
                mask=(sc.split.to_numpy()==split)&elig[:,mode]
                for name,success in outcomes.items():
                    rows.append(dict(condition=tag,split=split,persistent=mode,budget=budget,method=name,n=int(mask.sum()),rate=float(success[mask].mean())))
                    if tag=='clean':
                        for i in np.flatnonzero(mask):details.append(dict(anchor=i,family=F[i],split=split,persistent=mode,budget=budget,method=name,outcome=float(success[i])))
    return rows,details
def main():
    begin=time.perf_counter();ids,m,p=all_ids(np.arange(len(sc)));t,v,u=simulate(ids,m,p);elapsed=time.perf_counter()-begin
    print('clean branches',len(ids),'elapsed',round(elapsed,2),flush=True)
    e,y=labels(t,v,ids);Y=y.reshape(len(sc),2,N);E=e.reshape(len(sc),2,N)[:,:,0]
    # clean label table
    rows=pd.DataFrame(dict(anchor=ids,family=F[ids],split=sc.split.to_numpy()[ids],persistent=m,policy=np.array(POL)[p],eligible=e,witness=y,valid=v))
    rows.to_csv(OUT/'E5_clean_branches.csv',index=False)
    np.savez_compressed(OUT/'tank_clean_trajectories.npz',states=t,controls=u,valid=v,anchor=ids,persistent=m,policy=p)
    # exact same clean trajectories used for sensitivity, not independent branches
    ss=[]
    for tol,dwell,horizon in itertools.product([.5,.7,1.,1.5],[15,30,60],[120,240,480]):
        e1,y1=labels(t,v,ids,tol,dwell,horizon)
        for (split,mode,policy),idx in rows.groupby(['split','persistent','policy']).indices.items():
            n=e1[idx].sum();ss.append(dict(split=split,persistent=mode,policy=policy,tolerance=tol,dwell=dwell,horizon=horizon,eligible=int(n),witness=int(y1[idx].sum()),rate=y1[idx].sum()/n if n else np.nan))
    pd.DataFrame(ss).to_csv(OUT/'E3_tank_sensitivity.csv',index=False)
    feat=feature(pre,np.arange(len(sc)));prob,fixed=selector_eval(Y,E,feat,sc)
    (OUT/'E5_dev_rankings.json').write_text(json.dumps({k:[POL[j] for j in v] for k,v in fixed.items()},indent=2))
    met,det=policy_metrics(Y,E,prob,fixed,'clean')
    pd.DataFrame(det).to_csv(OUT/'E5_anchor_outcomes.csv',index=False)
    # noise in selector input only, no change to simulator or outcome; hold filling, deterministic RNG.
    nrng=np.random.default_rng(5103)
    for noise,missing,outage,delay in [(0.1,0,False,0),(.2,0,False,0),(.5,0,False,0),(1.,0,False,0),(0,.1,False,0),(0,.2,False,0),(0,.4,False,0),(0,0,True,0),(0,0,False,2),(.5,.2,True,2)]:
        hist=pre+nrng.normal(0,noise,pre.shape)
        mask=nrng.random(hist.shape)<missing
        if outage:mask[:,12:19,0]=True
        for tt in range(hist.shape[1]):hist[:,tt]=np.where(mask[:,tt],R[F] if tt==0 else hist[:,tt-1],hist[:,tt])
        if delay:hist=np.concatenate([np.repeat(hist[:,:1],delay,axis=1),hist[:,:-delay]],1)
        tag=f'noise_cm={noise};missing={missing};outage={outage};delay_steps={delay}'
        px,_=selector_eval(Y,E,feat,sc,feature(hist,np.arange(len(sc))))
        mm,_=policy_metrics(Y,E,px,fixed,tag);met+=mm
    pd.DataFrame(met).to_csv(OUT/'E4_E5_budget_metrics.csv',index=False)
    pred=[]
    for i in range(len(sc)):
        for mode in range(2):
            if E[i,mode]:
                for pp in range(N):pred.append((i,F[i],sc.split[i],mode,POL[pp],Y[i,mode,pp],prob[i,mode,pp]))
    pd.DataFrame(pred,columns=['anchor','family','split','persistent','policy','witness','probability']).to_csv(OUT/'E5_selector_predictions.csv',index=False)
    # E6 stratified per-policy raw outcomes, no averaging over ineligible anchors
    shifted=rows.merge(sc[['anchor','efficiency','fault','duration']],on='anchor')
    q=shifted[shifted.eligible].groupby(['split','persistent','efficiency','fault','duration','policy']).witness.agg(['size','sum','mean']).reset_index()
    q.to_csv(OUT/'E6_shift_strata.csv',index=False)
    # E2 solver verification: fixed outcome-independent selection of 6 families, each 3 fault severities + 2 modes, 2 policies.
    pick=[]
    for j in [2,13,25,33,41,46]:
        for severity in [.75,.55,.35]:
            ind=sc.index[(sc.family==j)&(sc.efficiency==severity)&(sc.fault==2)&(sc.duration==120)][0]
            for mode in [0,1]:
                for pol in [3,8]:pick.append((ind,mode,pol))
    verification=[]
    for ii,(ind,mode,pol) in enumerate(pick):
        a0=np.array([ind]);b0=np.array([bool(mode)]);c0=np.array([pol]);pos=ind*2*N+mode*N+pol
        for method in ['RK45','Radau']:
            start=time.perf_counter();tr,va,_=simulate(a0,b0,c0,solver=method);ref_time=time.perf_counter()-start
            ee,yy=labels(tr,va,a0)
            verification.append(dict(anchor=ind,family=F[ind],persistent=mode,policy=POL[pol],solver=method,max_sample_error=float(np.max(np.abs(tr-t[pos:pos+1]))),rmse=float(np.sqrt(np.mean((tr-t[pos:pos+1])**2))),rk4_witness=bool(y[pos]),reference_witness=bool(yy[0]),rk4_valid=bool(v[pos]),reference_valid=bool(va[0]),seconds=ref_time))
        if ii%12==0:print('solver checks',ii,'/',len(pick),flush=True)
    pd.DataFrame(verification).to_csv(OUT/'E2_solver_validation.csv',index=False)
    # E8 actual wall timings of vectorized query execution, not per-plant operational cost.
    timing=[]
    for count in [1,8,32,128,512]:
        for repeat in range(3):
            i=ids[:count];mo=m[:count];po=p[:count];start=time.perf_counter();simulate(i,mo,po);sec=time.perf_counter()-start
            timing.append(dict(batch=count,repeat=repeat,wall_seconds=sec,seconds_per_branch=sec/count))
    pd.DataFrame(timing).to_csv(OUT/'E8_timing.csv',index=False)
    print('complete',len(ids),'branches',len(verification),'adaptive solver comparisons',flush=True)
if __name__=='__main__':main()
