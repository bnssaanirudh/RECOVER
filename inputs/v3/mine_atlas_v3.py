"""Exploratory mining of finite-library witness availability, not intrinsic reachability."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss
P=Path('evidence/tep_v3')
a=pd.read_csv(P/'main_anchors.csv')
r=pd.read_csv(P/'main_rollouts.csv')
f=[c for c in a if c.startswith('x') and c[1:].isdigit()]
a=a.loc[a.eligible & a.anchor_outside.eq(True)].copy()
preds=[];summary=[]
for mode in (False,True):
    labels=r.query('persistent == @mode').groupby('anchor').witness.max().rename('y')
    data=a.merge(labels,on='anchor',validate='one_to_one')
    y=data.y.astype(int).to_numpy()
    if len(data)<4 or len(np.unique(y))<2:
        summary.append(dict(persistent=mode,status='insufficient outcome variation',n=len(data),positives=int(y.sum())))
        continue
    for group in ('seed','fault','joint_seed_fault'):
        if group=='joint_seed_fault':
            splits=[]
            for seed,fault in data[['seed','fault']].drop_duplicates().itertuples(index=False):
                tr=np.flatnonzero((data.seed!=seed)&(data.fault!=fault))
                te=np.flatnonzero((data.seed==seed)&(data.fault==fault))
                splits.append((tr,te))
        else:
            splits=list(LeaveOneGroupOut().split(data,y,data[group]))
        for method in ('prevalence','condition_lookup','anchor_score','history_logistic','history_rf'):
            p=np.full(len(data),np.nan)
            for train,test in splits:
                if method=='prevalence' or len(np.unique(y[train]))<2:
                    p[test]=y[train].mean();continue
                if method=='condition_lookup':
                    for j in test:
                        same=(data.iloc[train].fault.to_numpy()==data.iloc[j].fault)&(data.iloc[train].duration.to_numpy()==data.iloc[j].duration)
                        p[j]=(y[train][same].sum()+y[train].mean()*2)/(same.sum()+2)
                    continue
                cols=['anchor_score'] if method=='anchor_score' else f
                if method=='history_rf':
                    model=RandomForestClassifier(n_estimators=150,max_depth=4,min_samples_leaf=4,random_state=7,n_jobs=1)
                else:
                    model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=2000))
                model.fit(data.iloc[train][cols],y[train]);p[test]=model.predict_proba(data.iloc[test][cols])[:,1]
            assert np.isfinite(p).all()
            summary.append(dict(persistent=mode,split='leave_one_'+group+'_out',method=method,status='exploratory',n=len(y),positives=int(y.sum()),auroc=roc_auc_score(y,p),ap=average_precision_score(y,p),brier=brier_score_loss(y,p)))
            for i,v in enumerate(p):preds.append(dict(persistent=mode,split=group,method=method,anchor=data.iloc[i].anchor,y=y[i],prob=v))
pd.DataFrame(summary).to_csv(P/'mining_summary.csv',index=False)
pd.DataFrame(preds).to_csv(P/'mining_oof_predictions.csv',index=False)
print(pd.DataFrame(summary).to_string(index=False))
# Atlas with explicit denominator and unknown labels.
rr=r[r.anchor_outside].groupby(['anchor','fault','duration','persistent']).witness.max().reset_index()
atlas=rr.groupby(['fault','duration','persistent']).witness.agg(['size','sum']).reset_index().rename(columns={'size':'outside_anchors','sum':'witnessed'})
atlas['unresolved']=atlas.outside_anchors-atlas.witnessed
atlas.to_csv(P/'witness_atlas.csv',index=False)
