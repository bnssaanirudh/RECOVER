# Execute reviewed original helper/core cells only, not full production loops; same simulator and protocol.
import os,sys,json,zipfile
from pathlib import Path
import numpy as np,pandas as pd
BASE=Path(__file__).resolve().parent.parent
ROOTDIR=BASE.parent
nb=json.loads((BASE/'RECOVER_MTS_V4_01_Recovery_Portfolio_Optimization.ipynb').read_text())
os.environ['RECOVER_PROFILE']='paper'
os.environ['RECOVER_ROOT']=str(BASE/'v4_replay/scratch_original')
ns={}
for cell in (2,4):
    exec(compile(''.join(nb['cells'][cell]['source']),f'original_v4_cell_{cell}','exec'),ns)
# Verify calibration from original data, not fit new data.
with zipfile.ZipFile(ROOTDIR/'inputs/RECOVER_MTS_N1_02c9eae19bed87f5_evidence.zip') as z:
    import io,hashlib
    manifest=json.loads(z.read('files_sha256.json'))
    assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items())
    band=json.loads(z.read('band.json'))
    A=pd.read_csv(io.BytesIO(z.read('anchors.csv')))
    R=pd.read_csv(io.BytesIO(z.read('branches.csv')))
recomputed={'center':ns['CENTER'].tolist(),'scale':ns['SCALE'].tolist(),'threshold':ns['TH']}
# Explicitly freeze archived band on both original and new anchors; numerical calibration check separate.
print('Band max diffs:',np.max(abs(ns['CENTER']-band['center'])),np.max(abs(ns['SCALE']-band['scale'])),abs(ns['TH']-band['threshold']),flush=True)
ns['CENTER']=np.array(band['center']);ns['SCALE']=np.array(band['scale']);ns['TH']=band['threshold']
sel=[]
for seed in (34001,34008,35001,35002):
    for fault in (1,3,7):
        for dur in (.25,1.5):
            phase=('test_seen' if fault==1 else 'test_unseen') if seed<35000 else ('fresh_seen' if fault==1 else 'fresh_unseen')
            sel.append((phase,seed,fault,dur))
# run shard jobs in forked processes (exactly same immutable calibrated band)
from multiprocessing import get_context
def run_one(s):return ns['run_anchor'](*s)
with get_context('fork').Pool(4) as pool:
    result=[]
    for row in pool.imap_unordered(run_one,sel):
        result.append(row);print('Completed',len(result),'/',len(sel),row['anchor']['anchor'],flush=True)
a=pd.DataFrame([q['anchor'] for q in result]);r=pd.DataFrame([x for q in result for x in q['branches']])
a.to_csv(BASE/'v4_replay/anchors.csv',index=False);r.to_csv(BASE/'v4_replay/branches.csv',index=False)
old=r[r.seed<35000].merge(R,on=['anchor','mode','policy'],suffixes=('_new','_old'),validate='one_to_one')
assert len(old)==12*12
ac=a[a.seed<35000].merge(A,on='anchor',suffixes=('_new','_old'),validate='one_to_one')
featcols=[f'x{i:03d}' for i in range(188)]
summary={'archived_anchors':len(ac),'archived_branches':len(old),'anchor_outside_disagreements':int((ac.outside_new!=ac.outside_old).sum()),'anchor_score_max_abs_error':float(np.max(abs(ac.anchor_score_new-ac.anchor_score_old))),'feature_max_abs_error':float(np.max(abs(ac[[x+'_new' for x in featcols]].to_numpy()-ac[[x+'_old' for x in featcols]].to_numpy()))),'branch_disagreements':{k:int((old[k+'_new']!=old[k+'_old']).sum()) for k in ('outside','path_ok','dwell','witness','shutdown','steps')},'recomputed_band':recomputed,'archived_band':{k:band[k] for k in recomputed}}
# Train the exact dev-only policy ranking from original N1, evaluate fresh anchors only.
from sklearn.ensemble import RandomForestClassifier
C=ns['CANDIDATES'];out=[]
for mode in ('cleared','persistent'):
    y=R[(R['mode']==mode)&R.outside&R.policy.isin(C)].pivot(index='anchor',columns='policy',values='witness').astype(int)
    tr=A[(A.phase=='development')&A.eligible&A.outside].merge(y,on='anchor',validate='one_to_one')
    rank=sorted(C,key=lambda p:(-tr[p].mean(),C.index(p)));models={}
    for pol in C:
        target=tr[pol]
        models[pol]=float(target.mean()) if target.nunique()<2 else RandomForestClassifier(n_estimators=200,max_depth=5,min_samples_leaf=4,random_state=42,n_jobs=1).fit(tr[featcols],target)
    te=a[(a.seed>=35000)&a.eligible&a.outside].copy()
    for _,row in te.iterrows():
        q=r[(r.anchor==row.anchor)&(r['mode']==mode)].set_index('policy')
        pp=[models[k] if isinstance(models[k],float) else models[k].predict_proba(pd.DataFrame([row[featcols].to_dict()]))[0,1] for k in C]
        order=[C[j] for j in np.argsort(-np.array(pp),kind='stable')]
        for budget in (1,2,5):
            out.append(dict(anchor=row.anchor,seed=row.seed,fault=row.fault,phase=row.phase,mode=mode,budget=budget,learned=bool(q.loc[order[:budget],'witness'].any()),fixed=bool(q.loc[rank[:budget],'witness'].any()),oracle=bool(q.loc[C,'witness'].any())))
out=pd.DataFrame(out);out.to_csv(BASE/'v4_replay/fresh_budget.csv',index=False)
summary['fresh_anchors']=int((a.seed>=35000).sum());summary['fresh_outside']=int(a.loc[a.seed>=35000,'outside'].sum());summary['fresh_branches']=int((r.seed>=35000).sum())
if len(out):print(out.groupby(['phase','mode','budget'])[['learned','fixed','oracle']].agg(['size','mean']),flush=True)
# Independently reparse raw arrays, verify all fresh and archived labels using frozen band.
ncheck=0
for q in result:
    path=ns['ROOT']/'shards'/(q['anchor']['anchor']+'.npz')
    assert ns['sha'](path)==q['npz_sha256']
    with np.load(path,allow_pickle=False) as raw:
        for branch in q['branches']:
            prefix=branch['mode']+'__'+branch['policy']+'__'
            d={k:raw[prefix+k] for k in ('m','u','margin','shutdown','time','finite')}
            valid=len(d['m'])==2000 and d['finite'].all() and not d['shutdown'].any() and (d['margin']>=0).all() and ((d['u']>=-1e-9)&(d['u']<=100+1e-9)).all()
            zz=d['m'][:,band['indices']];n=len(zz)//100;means=zz[:100*n].reshape(n,100,6).mean(1);score=np.max(np.abs((means-np.array(band['center']))/np.array(band['scale'])),axis=1)
            dwell=len(score)==20 and bool(np.all(score[15:]<=band['threshold']))
            assert bool(valid)==branch['path_ok'] and dwell==branch['dwell'] and bool(valid and dwell and branch['outside'])==branch['witness'];ncheck+=1
summary['raw_labels_verified']=ncheck
(BASE/'v4_replay/summary.json').write_text(json.dumps(summary,indent=2))
print(summary,flush=True)
