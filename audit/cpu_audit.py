import os
from pathlib import Path
import json, hashlib, zipfile, glob, itertools, math
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
P=Path(__file__).resolve().parent; R=P.parent; S=R/'stage/results'; F=R/'final_work'
results=[]
def check(label,condition,detail=''):
    assert bool(condition), (label,detail)
    results.append(dict(check=label,result='PASS',detail=str(detail)))
    print(label,detail,flush=True)
def read(z,n):return pd.read_csv(z.open(n))
def eq(x,y):return np.allclose(x,y,rtol=1e-10,atol=1e-12,equal_nan=True)
idx=pd.read_csv(F/'consolidated/archive_index.csv')
for _,row in idx.iterrows():
 p=list(R.glob(row['name']))+list((R/'inputs').glob(row['name']))+list(Path(os.environ.get('RECOVER_GPU_ARCHIVES',R/'inputs/gpu')).glob(row['name']))
 check('archive '+row['name'],len(p)>0 and hashlib.sha256(p[0].read_bytes()).hexdigest()==row.sha256,str(row.bytes)+' bytes')
for n in [1,2]:
 z=zipfile.ZipFile(next((R/'inputs').glob(f'*N{n}_*zip')))
 manifest=json.loads(z.read('files_sha256.json'))
 check('N'+str(n)+' manifest',all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in manifest.items()),len(manifest))
 if n==1: z1=z
 else: z2=z
a=read(z1,'anchors.csv'); b=read(z1,'branches.csv')
check('TEP V4 branch grid',len(a)==486 and len(b)==5832 and b.groupby('anchor').size().eq(12).all() and not b.duplicated(['anchor','mode','policy']).any(),f'{len(a)} anchors / {len(b)} branches')
check('TEP V4 label conjunction',(b.witness==(b.outside & b.path_ok & b.dwell)).all(),len(b))
check('TEP V4 eligible outside counts',a.groupby('phase').outside.sum().sum()==240,a.groupby('phase').outside.sum().to_dict())
nom=read(z1,'nominal_test.csv');check('TEP nominal coverage',nom.blocks.sum()==400 and nom.inside.sum()==393, f'{nom.inside.sum()}/{nom.blocks.sum()}')
print('TEP policies',b.policy.unique(), 'mode',b['mode'].unique(),flush=True)
e=read(z1,'budget_eval.csv'); s=read(z1,'budget_summary.csv')
g=e.groupby(['phase','mode','k']).agg(n=('anchor','size'),learned_rate=('learned_topk','mean'),fixed_rate=('fixed_topk','mean')).reset_index()
j=s.merge(g,on=['phase','mode','k'],suffixes=('_old','_new'),validate='one_to_one')
check('TEP budget summary',len(j)==len(s)==len(g) and all(eq(j[x+'_old'],j[x+'_new']) for x in ['n','learned_rate','fixed_rate']),len(j))
print(g.to_string(index=False),flush=True)
p=read(z2,'predictions.csv'); m=read(z2,'mining_metrics.csv');r=[]
for (phase,mode,method),d in p.groupby(['phase','mode','method']):
 r.append(dict(phase=phase,mode=mode,method=method,n=len(d),positives=d.y.sum(),auroc=roc_auc_score(d.y,d.p) if d.y.nunique()>1 else np.nan,ap=average_precision_score(d.y,d.p) if d.y.nunique()>1 else np.nan,brier=brier_score_loss(d.y,d.p)))
j=m.merge(pd.DataFrame(r),on=['phase','mode','method'],suffixes=('_old','_new'),validate='one_to_one')
check('TEP mining metrics',len(j)==len(m)==len(r) and all(eq(j[x+'_old'],j[x+'_new']) for x in ['n','positives','auroc','ap','brier']),len(j))
q=read(z2,'prediction_sets.csv')
check('TEP prediction set flags',(q.covered==np.where(q.y.eq(1),q.include1,q.include0)).all() and (q.singleton==(q.include0^q.include1)).all(),len(q))
# TEP V4 replay independently reparse retained raw shard arrays.
zband=json.loads(z1.read('band.json')); rb=pd.read_csv(F/'v4_replay/branches.csv'); ra=pd.read_csv(F/'v4_replay/anchors.csv')
shards=list((F/'v4_replay/scratch_original').rglob('*.npz')); lookup={x.stem:x for x in shards}
check('TEP replay raw shard count',len(shards)==24,len(shards))
nr=0
for anchor, grp in rb.groupby('anchor'):
 with np.load(lookup[anchor],allow_pickle=False) as raw:
  for row in grp.itertuples():
   prefix=row.mode+'__'+row.policy+'__'; d={k:raw[prefix+k] for k in ('m','u','margin','shutdown','time','finite')}
   validity=len(d['m'])==2000 and d['finite'].all() and not d['shutdown'].any() and (d['margin']>=0).all() and ((d['u']>=-1e-9)&(d['u']<=100+1e-9)).all()
   zz=d['m'][:,zband['indices']];n=len(zz)//100;mean=zz[:100*n].reshape(n,100,6).mean(1); score=np.max(np.abs((mean-np.array(zband['center']))/np.array(zband['scale'])),axis=1)
   dwell=len(score)==20 and bool(np.all(score[15:]<=zband['threshold']))
   assert validity==row.path_ok and dwell==row.dwell and (validity and dwell and row.outside)==row.witness
   nr+=1
check('TEP raw replay branch labels',nr==288,nr)
# Tank raw trajectory labels, all sensitivities, selector outputs from stored probability scores.
t=np.load(S/'tank_clean_trajectories.npz'); par=np.load(S/'tank_parameters.npz'); d=pd.read_csv(S/'E5_clean_branches.csv'); anchor=pd.read_csv(S/'tank_anchors.csv'); 
state=t['states']; v=t['valid']; fam=d.family.to_numpy(); ids=t['anchor']
check('Tank raw branch alignment',len(d)==len(state)==15552 and np.array_equal(ids,d.anchor) and np.array_equal(t['persistent'],d.persistent),state.shape)
err=np.max(np.abs(state[:,:,:2]-par['R'][fam,None,:2]),axis=2)
def labels(tol,dwell,horizon):
 e=err[:,0]>tol
 return e,e&v&(err[:,(horizon-dwell)//5:horizon//5+1]<=tol).all(1)
el,y=labels(.7,30,240)
check('Tank base labels',np.array_equal(el,d.eligible) and np.array_equal(y,d.witness) and np.array_equal(v,d.valid),len(d))
check('Tank stored valid trajectories',np.isfinite(state[v]).all() and (state[v]>=.05).all() and (state[v]<=30).all(),int(v.sum()))
s=pd.read_csv(S/'E3_tank_sensitivity.csv'); rows=[]
for tol,dwell,horizon in itertools.product([.5,.7,1.,1.5],[15,30,60],[120,240,480]):
 e1,y1=labels(tol,dwell,horizon)
 for (split,mode,policy),ix in d.groupby(['split','persistent','policy']).indices.items():
  rows.append(dict(split=split,persistent=mode,policy=policy,tolerance=tol,dwell=dwell,horizon=horizon,eligible=e1[ix].sum(),witness=y1[ix].sum()))
j=s.merge(pd.DataFrame(rows),on=['split','persistent','policy','tolerance','dwell','horizon'],suffixes=('_old','_new'),validate='one_to_one')
check('Tank sensitivity grid',len(j)==len(s)==len(rows) and all(eq(j[x+'_old'],j[x+'_new']) for x in ['eligible','witness']),len(j))
N=9; pol=d.policy.unique(); Y=y.reshape(-1,2,N); E=el.reshape(-1,2,N)[:,:,0]; splits=anchor.split.to_numpy()
hist=par['pre']; f=anchor.family.to_numpy(); err0=hist-par['R'][f,None,:]; feat=np.c_[err0[:,-1],err0.mean(1),err0.std(1),err0[:,-1]-err0[:,0],par['g'][f],par['R'][f]]
probs=np.zeros_like(Y,dtype=float); fixed={}; old=json.loads((S/'E5_dev_rankings.json').read_text())
for mode in [0,1]:
 train=(splits=='train')&E[:,mode]; dev=(splits=='dev')&E[:,mode]
 for k in range(N):
  yy=Y[train,mode,k]; probs[:,mode,k]=yy.mean() if len(np.unique(yy))<2 else make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,C=.3)).fit(feat[train],yy).predict_proba(feat)[:,1]
 chosen=[];remain=np.ones(dev.sum(),bool)
 for k in range(N):
  gains=[(Y[dev,mode,j]&remain).sum() if j not in chosen else -1 for j in range(N)]; j=int(np.argmax(gains));chosen.append(j);remain&=~Y[dev,mode,j]
 fixed[mode]=chosen
 check('Tank development greedy mode '+str(mode),list(pol[chosen])==old[str(mode)],list(pol[chosen]))
pred=pd.read_csv(S/'E5_selector_predictions.csv'); po=np.array([probs[r.anchor,r.persistent,list(pol).index(r.policy)] for r in pred.itertuples()])
check('Tank refitted logistic selector',eq(po,pred.probability),f'max probability difference {np.max(abs(po-pred.probability)):.3g}')
met=pd.read_csv(S/'E4_E5_budget_metrics.csv').query("condition=='clean'"); recount=[]
for row in met.itertuples():
 m=row.persistent; k=row.budget; elig=(splits==row.split)&E[:,m]; yy=Y[elig,m]; count=yy.sum(1); order=np.argsort(-probs[elig,m],axis=1,kind='stable')[:,:k]
 vals={'dev_greedy':yy[:,fixed[m][:k]].any(1),'logistic':np.take_along_axis(yy,order,axis=1).any(1),'random_expected':np.array([1-math.comb(N-int(q),k)/math.comb(N,k) if N-int(q)>=k else 1 for q in count]),'finite_pool_oracle':yy.any(1)}
 recount.append(dict(split=row.split,persistent=m,budget=k,method=row.method,n=elig.sum(),rate=vals[row.method].mean()))
j=met.merge(pd.DataFrame(recount),on=['split','persistent','budget','method'],suffixes=('_old','_new'))
check('Tank clean matched-budget rates',len(j)==len(met) and eq(j.n_old,j.n_new) and eq(j.rate_old,j.rate_new),len(j))
print(pd.DataFrame(recount).query("split=='test_shift' and budget==2").to_string(index=False),flush=True)
g=pd.read_csv(S/'E4_closedloop_branches.csv.gz');s=pd.read_csv(S/'E4_closedloop_summary.csv')
print('closedloop splits',g.split.unique(),flush=True)
keys=['split','persistent','policy','noise_cm','missing','outage']
gg=g[g.eligible].groupby(keys).agg(n=('anchor','size'),witness_rate=('witness','mean'),valid_rate=('valid','mean')).reset_index()
j=s.merge(gg,on=keys,suffixes=('_old','_new'),validate='one_to_one')
check('Tank closed loop robustness summaries',len(j)==len(s)==len(gg) and all(eq(j[x+'_old'],j[x+'_new']) for x in ['n','witness_rate','valid_rate']),f'{len(g)} raw branches / {len(j)} groups')
e2=pd.read_csv(S/'E2_solver_validation.csv')
check('Tank adaptive solver agreement',len(e2)==144 and (e2.rk4_witness==e2.reference_witness).all() and (e2.rk4_valid==e2.reference_valid).all(),f'{len(e2)} comparisons; max {e2.max_sample_error.max()}')
e7=pd.read_csv(S/'E7_certificate_stress.csv')
check('Exact rational fixture labels',len(e7)==216 and (e7.primal_verified==e7.true_feasible).all() and (e7.certified==~e7.true_feasible).all(),len(e7))
g=pd.read_csv(F/'gradient_free/per_query.csv.gz'); s=pd.read_csv(F/'gradient_free/seed_summary.csv')
keys=['split','persistent','method','query','seed']; gg=g[g.eligible].groupby(keys).cumulative_witness.agg(['size','sum','mean']).reset_index()
j=s.merge(gg,on=keys,suffixes=('_old','_new'))
check('Continuous search budget summaries',len(j)==len(s)==len(gg) and all(eq(j[x+'_old'],j[x+'_new']) for x in ['size','sum','mean']),f'{len(g)} query rows')
for p in F.glob('*.ipynb'):
 notebook=json.loads(p.read_text()); compile_count=0
 for c in notebook['cells']:
  if c['cell_type']!='code':continue
  code=''.join(c['source'])
  # IPython magics/shell commands aren't valid Python syntax.
  code='\n'.join('pass' if ln.lstrip().startswith(('%','!')) else ln for ln in code.splitlines())
  compile(code,p.name,'exec');compile_count+=1
 check('Notebook syntax '+p.name,compile_count>0,compile_count)
pd.DataFrame(results).to_csv(P/'cpu_checks.csv',index=False)
print('ALL CHECKS COMPLETE',len(results))
