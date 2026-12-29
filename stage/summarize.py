"""Group-aware inference and reproducibility checks for final CPU panel."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import itertools,json
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tank_cpu as t
OUT=t.OUT
def boot_rows(d,group,x,y,seed=131):
    fams=d.groupby(group)[[x,y]].mean()
    a=(fams[x]-fams[y]).to_numpy();r=np.random.default_rng(seed);v=r.choice(a,(5000,len(a)),replace=True).mean(1)
    return dict(groups=len(a),difference=float(a.mean()),lo=float(np.quantile(v,.025)),hi=float(np.quantile(v,.975)))
def main():
    rows=[]
    d=pd.read_csv(OUT/'E5_anchor_outcomes.csv')
    for (s,m,b),z in d.groupby(['split','persistent','budget']):
        q=z.pivot(index=['anchor','family'],columns='method',values='outcome').reset_index()
        for a,c in [('logistic','dev_greedy'),('logistic','random_expected'),('dev_greedy','random_expected')]:
            rows.append(dict(split=s,persistent=m,budget=b,contrast=f'{a} minus {c}',**boot_rows(q,'family',a,c)))
    pd.DataFrame(rows).to_csv(OUT/'E5_family_bootstrap.csv',index=False)
    # TEP seed-cluster exploratory intervals (not independent disturbances).
    tep=pd.read_csv(OUT/'E1_TEP_trace_replay.csv')
    q=tep[(tep.panel=='main')&tep.anchor_outside].pivot(index=['anchor','seed','persistent'],columns='policy',values='witness').reset_index()
    r=[]
    for m,z in q.groupby('persistent'):
        r.append(dict(persistent=m,contrast='restart minus feedback',**boot_rows(z,'seed','restart','feedback')))
    pd.DataFrame(r).to_csv(OUT/'E1_TEP_seed_bootstrap.csv',index=False)
    # pre-anchor corruption calibration, using the same feature generator and perturbation sequence as E4
    branch=pd.read_csv(OUT/'E5_clean_branches.csv');y=branch.witness.to_numpy().reshape(len(t.sc),2,t.N);e=branch.eligible.to_numpy().reshape(len(t.sc),2,t.N)[:,:,0]
    feat=t.feature(t.pre,np.arange(len(t.sc)));nrng=np.random.default_rng(5103)
    conditions=[(0.,0.,False,0),(0.1,0,False,0),(.2,0,False,0),(.5,0,False,0),(1.,0,False,0),(0,.1,False,0),(0,.2,False,0),(0,.4,False,0),(0,0,True,0),(0,0,False,2),(.5,.2,True,2)]
    cal=[]
    for ix,(noise,missing,outage,delay) in enumerate(conditions):
        if ix==0:hist=t.pre
        else:
            hist=t.pre+nrng.normal(0,noise,t.pre.shape)
            mask=nrng.random(hist.shape)<missing
            if outage:mask[:,12:19,0]=True
            for tt in range(hist.shape[1]):hist[:,tt]=np.where(mask[:,tt],t.R[t.F] if tt==0 else hist[:,tt-1],hist[:,tt])
            if delay:hist=np.concatenate([np.repeat(hist[:,:1],delay,axis=1),hist[:,:-delay]],1)
        p,_=t.selector_eval(y,e,feat,t.sc,t.feature(hist,np.arange(len(t.sc))))
        for s,m in itertools.product(['test_interpolation','test_shift'],[0,1]):
            mask=(t.sc.split.to_numpy()==s)&e[:,m];pp=p[mask,m].ravel();yy=y[mask,m].ravel();ece=0
            bins=np.minimum(np.floor(pp*10).astype(int),9)
            for kk in range(10):
                b=bins==kk
                if b.any():ece+=b.mean()*abs(pp[b].mean()-yy[b].mean())
            cal.append(dict(condition='clean' if ix==0 else f'noise_cm={noise};missing={missing};outage={outage};delay_steps={delay}',split=s,persistent=m,n_policy_predictions=len(pp),brier=np.mean((pp-yy)**2),ece10=ece))
    pd.DataFrame(cal).to_csv(OUT/'E4_selector_calibration.csv',index=False)
    # compact figures: the nine-candidate learned and dev fixed selection at a two-query budget;
    # separately label one-query MPC (not a candidate in the finite pool).
    m=pd.read_csv(OUT/'E4_E5_budget_metrics.csv')
    b=m[(m.condition=='clean')&(m.budget==2)]
    mp=pd.read_csv(OUT/'E5_MPC_branches.csv')
    figures=OUT/'figures';figures.mkdir(exist_ok=True)
    fig,axs=plt.subplots(1,2,figsize=(9,3.7),sharey=True)
    for ax,split in zip(axs,['test_interpolation','test_shift']):
        ax.set_title('Held-out interpolation' if split.endswith('interpolation') else 'Held-out valve shift')
        for i,(method,label,col) in enumerate([('dev_greedy','Dev fixed (B=2)','#2166ac'),('logistic','Logistic (B=2)','#b2182b'),('random_expected','Random (B=2)','#999999'),('finite_pool_oracle','Pool oracle','#369949')]):
            z=b[(b.split==split)&(b.method==method)].sort_values('persistent')
            ax.bar(np.arange(2)+(i-1.5)*.18,z.rate,width=.17,color=col,label=label)
        for j in [0,1]:
            z=mp[(mp.split==split)&(mp.persistent==bool(j))&mp.eligible]
            ax.scatter(j,z.witness.mean(),marker='D',c='black',s=42,label='MPC (B=1)' if j==0 else None,zorder=5)
        ax.set_xticks([0,1],['Cleared','Persistent']);ax.set_ylim(0,1.05);ax.grid(axis='y',alpha=.2)
    axs[0].set_ylabel('Recovery-witness yield');handles,labs=axs[0].get_legend_handles_labels();fig.legend(handles,labs,loc='lower center',ncol=3,frameon=False,fontsize=8)
    fig.tight_layout(rect=[0,.17,1,1]);fig.savefig(figures/'E5_policy_shift.png',dpi=300);fig.savefig(figures/'E5_policy_shift.pdf');plt.close(fig)
    # Verify raw clean trace labels against output table by direct endpoint+dwell recomputation.
    with np.load(OUT/'tank_clean_trajectories.npz') as a:
        eid=a['anchor'];m1=a['persistent'];p1=a['policy'];assert np.array_equal(eid,branch.anchor) and np.array_equal(m1,branch.persistent)
        assert np.array_equal(np.array(t.POL)[p1],branch.policy)
        er=np.max(np.abs(a['states'][:,42:49,:2]-t.R[t.F[eid],None,:2]),axis=(1,2))
        witness=(er<=.7)&a['valid']&branch.eligible.to_numpy()
        assert np.array_equal(witness,branch.witness)
        assert ((a['controls']>=0)&(a['controls']<=10)).all()
    print('all archived clean branch labels revalidated; grouped comparisons and calibration saved')
if __name__=='__main__':main()
