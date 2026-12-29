"""Nominal-model, full-state, input-constrained linear MPC comparator.
Separate single-policy comparator; not included in the nine-candidate selector pool.
Model parameters are known; true fault intensities are not. Simulation only.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import time
import numpy as np,pandas as pd
from scipy.linalg import expm,solve_discrete_are,block_diag
import tank_cpu as t
from pathlib import Path
HORIZON=8;ITER=80
def construct():
    HH=[];GG=[];LL=[]
    for j in range(48):
        f=np.array([j]);h=t.R[j:j+1];u=t.U[j:j+1];e=np.ones((1,2));d=1e-5
        F=np.column_stack([(t.rhs(h+np.eye(4)[i]*d,u,f,e)-t.rhs(h-np.eye(4)[i]*d,u,f,e))[0]/(2*d) for i in range(4)])
        B=np.column_stack([(t.rhs(h,u+np.eye(2)[i]*d,f,e)-t.rhs(h,u-np.eye(2)[i]*d,f,e))[0]/(2*d) for i in range(2)])
        # integrate lower-level state error, exactly the nominal augmented structure used by LQI
        Fa=np.zeros((6,6));Fa[:4,:4]=F;Fa[4:,:2]=np.eye(2);Ba=np.r_[B,np.zeros((2,2))]
        ab=np.zeros((8,8));ab[:6,:6]=Fa;ab[:6,6:]=Ba;ab=expm(ab*t.CTRL)
        Ad,Bd=ab[:6,:6],ab[:6,6:];Q=np.diag([1,1,.1,.1,.001,.001]);Ru=np.eye(2)*.7
        S=solve_discrete_are(Ad,Bd,Q,Ru)
        M=np.vstack([np.linalg.matrix_power(Ad,i+1) for i in range(HORIZON)])
        N=np.zeros((6*HORIZON,2*HORIZON))
        for i in range(HORIZON):
            for k in range(i+1):N[6*i:6*i+6,2*k:2*k+2]=np.linalg.matrix_power(Ad,i-k)@Bd
        Qb=block_diag(*([Q]*(HORIZON-1)+[S]));Rb=block_diag(*([Ru]*HORIZON))
        hh=2*(N.T@Qb@N+Rb);gg=2*N.T@Qb@M
        L=np.linalg.eigvalsh(hh)[-1];HH.append(hh);GG.append(gg);LL.append(L)
    return np.array(HH),np.array(GG),np.array(LL)
def main():
    start=time.perf_counter();hh,gg,ll=construct()
    idx=np.flatnonzero(t.sc.split.str.startswith('test'));ids=np.repeat(idx,2);mode=np.tile([False,True],len(idx));f=t.F[ids];n=len(ids)
    h=t.anchor[ids].copy();eff=np.where(mode[:,None],t.eff[ids],1.);z=np.zeros((n,2));lo=-np.tile(t.U[f],(1,HORIZON));hi=10+lo
    HH,GG,L=hh[f],gg[f],ll[f,None]
    x=np.zeros((n,2*HORIZON));valid=(h>=.05).all(1)&(h<=30).all(1);traj=np.empty((n,t.H//t.CTRL+1,4),np.float32);traj[:,0]=h
    residual=[]
    for step in range(t.H//t.CTRL):
        err=h-t.R[f];z=np.clip(z+t.CTRL*err[:,:2],-500,500)
        g=np.einsum('nij,nj->ni',GG,np.c_[err,z]); x=np.c_[x[:,2:],x[:,-2:]];y=x.copy();acc=1.
        for _ in range(ITER):
            grad=np.einsum('nij,nj->ni',HH,y)+g
            xn=np.clip(y-grad/L,lo,hi)
            an=(1+np.sqrt(1+4*acc*acc))/2
            y=xn+(acc-1)/an*(xn-x);x=xn;acc=an
        grad=np.einsum('nij,nj->ni',HH,x)+g
        r=np.max(np.abs(x-np.clip(x-grad/L,lo,hi)),axis=1);residual.append(r)
        u=np.clip(t.U[f]+x[:,:2],0,10)
        for _ in range(t.CTRL):
            h=t.rk4(h,u,f,eff,1);valid&=np.isfinite(h).all(1)&(h>=.05).all(1)&(h<=30).all(1)
        traj[:,step+1]=h
    elig,y=t.labels(traj,valid,ids);rr=np.array(residual)
    d=pd.DataFrame(dict(anchor=ids,family=f,split=t.sc.split.to_numpy()[ids],persistent=mode,policy='nominal_input_constrained_MPC',eligible=elig,witness=y,valid=valid,max_scaled_projected_residual=rr.max(0)))
    d.to_csv(t.OUT/'E5_MPC_branches.csv',index=False)
    print('elapsed',time.perf_counter()-start,'branches',len(d),'max residual',rr.max(),'p95 residual',np.quantile(rr,.95),flush=True)
    print(d[d.eligible].groupby(['split','persistent']).witness.agg(['size','sum','mean']),flush=True)
if __name__=='__main__':main()
