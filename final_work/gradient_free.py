"""Additional matched-query continuous PI gain search, exploratory.
The model is only used to simulate candidate trajectories. Results separate from finite-pool oracle.
Search parameter bounds and starting point fixed from nominal PI range, no held-out labels for selection.
"""
import os,sys,time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'stage'));import tank_cpu as t
OUT=Path(__file__).resolve().parent/'gradient_free';OUT.mkdir(exist_ok=True)
def sim(ids,persistent,gain):
    f=t.F[ids];h=t.anchor[ids].copy();z=np.zeros((len(ids),2));eff=np.where(persistent[:,None],t.eff[ids],1.)
    tr=np.zeros((len(ids),t.H//t.CTRL+1,4),np.float32);tr[:,0]=h;valid=(h>=.05).all(1)&(h<=30).all(1)
    for step in range(t.H//t.CTRL):
        error=h[:,:2]-t.R[f,:2];z=np.clip(z+t.CTRL*error,-500,500)
        u=np.clip(t.U[f]-gain[:,:1]*error-gain[:,1:]*z,0,10)
        for _ in range(t.CTRL):
            h=t.rk4(h,u,f,eff,1.)
            valid&=np.isfinite(h).all(1)&(h>=.05).all(1)&(h<=30).all(1)
        tr[:,step+1]=h
    e,y=t.labels(tr,valid,ids)
    terminal=np.max(np.abs(tr[:,42:49,:2]-t.R[f,None,:2]),axis=(1,2))
    # Minimize dwell error subject to sampled validity; failure penalty exceeds admissible level range.
    objective=terminal+100*(~valid)
    return y,valid,objective,e
def main():
    idx=np.flatnonzero(t.sc.split.str.startswith('test'));ids=np.repeat(idx,2);mode=np.tile([False,True],len(idx))
    lo=np.log([.1,.003]);hi=np.log([1.5,.1]);start=np.log([.45,.02])
    rows=[];ts=time.perf_counter()
    for seed in [9001,9002,9003]:
        for method in ['uniform_random','adaptive_perturb']:
            gen=np.random.default_rng(seed);best=np.tile(start,(len(ids),1));cost=np.full(len(ids),np.inf);ever=np.zeros(len(ids),bool)
            for query in range(1,9):
                if query==1:x=np.tile(start,(len(ids),1))
                elif method=='uniform_random':x=gen.uniform(lo,hi,(len(ids),2))
                else:
                    # Candidate generated only from previous observed simulation objective; no test label lookahead.
                    scale=.60 if query<=4 else .30
                    x=np.clip(best+gen.normal(0,scale,(len(ids),2)),lo,hi)
                y,valid,obj,eligible=sim(ids,mode,np.exp(x));improve=obj<cost;best[improve]=x[improve];cost=np.minimum(cost,obj);ever|=y
                df=pd.DataFrame(dict(seed=seed,method=method,query=query,anchor=ids,family=t.F[ids],split=t.sc.split.to_numpy()[ids],persistent=mode,kp=np.exp(x[:,0]),ki=np.exp(x[:,1]),candidate_valid=valid,candidate_witness=y,cumulative_witness=ever.copy(),objective=obj,eligible=eligible))
                rows.append(df);print(seed,method,query,flush=True)
    d=pd.concat(rows,ignore_index=True);d.to_csv(OUT/'per_query.csv.gz',index=False)
    d[d.eligible].groupby(['split','persistent','method','query','seed']).cumulative_witness.agg(['size','sum','mean']).reset_index().to_csv(OUT/'seed_summary.csv',index=False)
    print('actual simulator calls',len(d),'elapsed',time.perf_counter()-ts)
if __name__=='__main__':main()
