"""Exploratory modified-TEP experiment. Fixed protocol, no physical control."""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
from recover_mts.sim.tep_branch import TEPBranch
from tep_studio import __version__ as VERSION
OUT=Path('evidence/tep_v3');OUT.mkdir(parents=True,exist_ok=True)
DT=.005;BLOCK=.05;WARM=.5;HORIZON=1.;DEADLINE=.75
DURS=(.25,.75,1.5);FAULTS=(1,2,4,5,6)
CAL_SEEDS=(11001,11002,11003,11004,11005,11006)
SEEDS=tuple(range(22001,22009))
SIGNALS=('reactor_pressure','reactor_temperature','reactor_level','separator_level','stripper_level','separator_temperature')
POLICIES=('feedback','restart','hold')
def nsteps(t,dt): return round(t/dt)
def arrays(records):
    return np.stack([x[0] for x in records]),np.stack([x[1] for x in records])
def valid(records,expected):
    return len(records)==expected and all(not r[3] and r[4] and r[2]>=0 and np.all((r[1]>=-1e-9)&(r[1]<=100+1e-9)) for r in records)
def blockmean(x,dt):
    n=nsteps(BLOCK,dt);k=len(x)//n
    return x[:k*n].reshape(k,n,-1).mean(1)
def scores(m,idx,dt,center,scale):
    return np.max(np.abs((blockmean(m[:,idx],dt)-center)/scale),axis=1)
def features(m,u,idx,dt):
    n=min(len(m),nsteps(.25,dt));m=m[-n:];u=u[-n:]
    return np.r_[m[-1],m.mean(0),m.std(0),m[-1]-m[0],u[-1],u.mean(0)]
def calibration(dt):
    all_b=[]
    for seed in CAL_SEEDS:
        p=TEPBranch(seed,dt);idx=[v.name for v in p.sim.schema.measurements]
        idx=[idx.index(a) for a in SIGNALS]
        rec=p.run(nsteps(3.,dt))
        if not valid(rec,nsteps(3.,dt)):raise RuntimeError('nominal calibration failure')
        m,_=arrays(rec);all_b.append(blockmean(m[nsteps(WARM,dt):,idx],dt))
    z=np.vstack(all_b);center=np.median(z,axis=0);scale=np.maximum(np.median(np.abs(z-center),axis=0)*1.4826,1e-6)
    threshold=float(np.quantile(np.max(np.abs((z-center)/scale),axis=1),.995))
    return idx,center,scale,threshold,len(z)
def main(dt=DT,seeds=SEEDS,tag='main'):
    start=time.perf_counter();idx,center,scale,th,n=calibration(dt)
    cfg=dict(version=VERSION,dt=dt,block=BLOCK,warm=WARM,horizon=HORIZON,deadline=DEADLINE,calibration_seeds=CAL_SEEDS,test_seeds=seeds,fault_ids=FAULTS,nominal_blocks=n,center=center.tolist(),scale=scale.tolist(),threshold=th,signals=SIGNALS,policies=POLICIES,fault_durations=DURS)
    (OUT/f'{tag}_protocol.json').write_text(json.dumps(cfg,indent=2))
    rows=[];anchors=[];traces=[];nominal=[]
    for seed in seeds:
        p=TEPBranch(seed,dt); rec=p.run(nsteps(3.,dt));m,_=arrays(rec)
        s=scores(m[nsteps(WARM,dt):],idx,dt,center,scale)
        nominal.append(dict(seed=seed,valid=valid(rec,nsteps(3.,dt)),blocks=len(s),inside=int((s<=th).sum())))
        for fault in FAULTS:
            for dur in DURS:
                p=TEPBranch(seed,dt);warm=p.run(nsteps(WARM,dt));pre=p.run(nsteps(dur,dt),fault)
                aid=f'{seed}_{fault}_{dur}'
                if not valid(warm,nsteps(WARM,dt)) or not valid(pre,nsteps(dur,dt)):
                    anchors.append(dict(anchor=aid,seed=seed,fault=fault,duration=dur,eligible=False,reason='pre_anchor_path_failed'));continue
                m,u=arrays(pre);s=scores(m,idx,dt,center,scale);outside=bool(s[-1]>th)
                a=p.snapshot()
                anchors.append(dict(anchor=aid,seed=seed,fault=fault,duration=dur,eligible=True,anchor_outside=outside,anchor_score=float(s[-1]),**{f'x{i:03d}':float(v) for i,v in enumerate(features(m,u,idx,dt))}))
                for persistent in (False,True):
                    for policy in POLICIES:
                        p.restore(a,policy)
                        r=p.run(nsteps(HORIZON,dt),fault if persistent else 0,policy)
                        m2,_=arrays(r);ss=scores(m2,idx,dt,center,scale)
                        ok=valid(r,nsteps(HORIZON,dt))
                        dwell_start=nsteps(DEADLINE,BLOCK)
                        target=bool(len(ss)==nsteps(HORIZON,BLOCK) and np.all(ss[dwell_start:]<=th))
                        success=bool(ok and target and outside)
                        outcome='witness' if success else ('already_in_band' if not outside else 'unresolved')
                        rows.append(dict(anchor=aid,seed=seed,fault=fault,duration=dur,persistent=persistent,policy=policy,anchor_outside=outside,valid_path=ok,target_dwell=target,witness=success,outcome=outcome,shutdown=any(x[3] for x in r),steps=len(r),endpoint_score=float(ss[-1]) if len(ss) else None,min_sampled_margin=min(x[2] for x in r)))
                        for b,score in enumerate(ss):traces.append(dict(anchor=aid,persistent=persistent,policy=policy,block=b+1,score=float(score)))
    df=pd.DataFrame(rows);aa=pd.DataFrame(anchors);nn=pd.DataFrame(nominal)
    df.to_csv(OUT/f'{tag}_rollouts.csv',index=False);aa.to_csv(OUT/f'{tag}_anchors.csv',index=False);nn.to_csv(OUT/f'{tag}_nominal.csv',index=False);pd.DataFrame(traces).to_csv(OUT/f'{tag}_score_traces.csv.gz',index=False,compression='gzip')
    summ=df.groupby(['persistent','policy']).agg(rollouts=('witness','size'),outside=('anchor_outside','sum'),witness=('witness','sum'),valid=('valid_path','sum'),target=('target_dwell','sum'),shutdown=('shutdown','sum')).reset_index()
    summ.to_csv(OUT/f'{tag}_summary.csv',index=False)
    print(tag,'anchors',len(aa),'eligible',aa.eligible.sum(),'outside',aa.anchor_outside.sum(),'nominal blocks',nn.inside.sum(),nn.blocks.sum(),'seconds',round(time.perf_counter()-start,2))
    print(summ.to_string(index=False),flush=True)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--fine',action='store_true');args=parser.parse_args()
    main(.0005,SEEDS[:2],'fine') if args.fine else main()
