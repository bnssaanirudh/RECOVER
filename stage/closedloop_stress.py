"""E4: post-anchor feedback sensor corruption, independent of selector-input corruption."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,pandas as pd
import tank_cpu as t
def main():
    idx=np.flatnonzero(t.sc.split.str.startswith('test'))
    ids,m,p=t.all_ids(idx)
    # independently reproduce clean labels on the exact held-out cohort
    clean=pd.read_csv(t.OUT/'E5_clean_branches.csv')
    cr=clean[clean.split.str.startswith('test')].reset_index(drop=True)
    results=[]
    for noise,missing,outage in [(0.,0.,False),(.2,0.,False),(.5,0.,False),(1.,0.,False),(0.,.2,False),(0.,.4,False),(0.,0.,True),(.5,.2,True)]:
        ts,v,_=t.simulate(ids,m,p,noise=noise,miss=missing,outage=outage,seed=4998)
        e,y=t.labels(ts,v,ids)
        if noise==missing==0 and not outage:
            assert np.array_equal(y,cr.witness) and np.array_equal(v,cr.valid)
        frame=pd.DataFrame(dict(anchor=ids,family=t.F[ids],split=t.sc.split.to_numpy()[ids],persistent=m,policy=np.array(t.POL)[p],eligible=e,witness=y,valid=v,noise_cm=noise,missing=missing,outage=outage))
        results.append(frame)
        print(noise,missing,outage,len(frame),flush=True)
    df=pd.concat(results);df.to_csv(t.OUT/'E4_closedloop_branches.csv.gz',index=False)
    df[df.eligible].groupby(['split','persistent','policy','noise_cm','missing','outage']).agg(n=('witness','size'),witness_rate=('witness','mean'),valid_rate=('valid','mean')).reset_index().to_csv(t.OUT/'E4_closedloop_summary.csv',index=False)
if __name__=='__main__':main()
