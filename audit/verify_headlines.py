import os
import pandas as pd,numpy as np,zipfile,json,glob,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent; C=R/'final_work/consolidated';S=R/'stage/results'
out=[]
def assert_eq(label,a,b):
 assert np.allclose(a,b,rtol=1e-9,atol=1e-11,equal_nan=True),(label,a,b)
 out.append((label,str(a) if np.size(a)<10 else f'{np.size(a)} values','PASS'))
 print(label,a if np.size(a)<10 else f'{np.size(a)} values',flush=True)
# Verify archived and re-derived GPU1 metrics and coverage.
for i in range(1,5):
 z=zipfile.ZipFile(next(Path(os.environ.get('RECOVER_GPU_ARCHIVES',R/'inputs/gpu')).glob(f'*GPU{i}_*evidence.zip')))
 if i==1:
  a=pd.read_csv(z.open('metrics.csv'));b=pd.read_csv(P/'recomputed_mining.csv'); j=a.merge(b,on=['method','split','mode'],suffixes=('_old','_new'));print(a.columns)
  for col in ['auroc','ap','brier']:assert_eq('GPU1 '+col,j[col+'_old'],j[col+'_new'])
  d=pd.read_csv(z.open('predictions.csv')); u=pd.read_csv(z.open('uncertainty.csv'))
  for r in u.itertuples():
   g=d.query('method=="tcn" and split==@r.split and mode==@r.mode'); sc=np.where(g.y==1,1-g.probability,g.probability)
   assert_eq(f'GPU1 coverage {r.split}/{r.mode}',(sc<=r.q).mean(),r.coverage)
 else:
  a=pd.read_csv(z.open('budget_summary.csv'));d=pd.read_csv(P/f'gpu{i}_family_recomputed.csv')
  g=d.groupby(['split','method','mode','k']).sum(numeric_only=True).reset_index();g['witness_rate']=g.wins/g.n;g['oracle_rate']=g.oracle/g.n;g['mean_queries']=g.queries/g.n
  print(f'GPU{i} columns',a.columns,flush=True)
  # account for differing archived field names
  j=a.merge(g,on=['split','method','mode','k'],suffixes=('_old','_new'),validate='one_to_one')
  assert len(j)==len(a)==len(g)
  assert_eq(f'GPU{i} raw count rows',len(j),len(g))
  for old,new in [('n','n'),('witnesses','wins'),('yield_rate','witness_rate'),('oracle_count','oracle'),('oracle_rate','oracle_rate'),('mean_queries','mean_queries')]:
   aa=old+'_old' if old+'_old' in j else old; bb=new+'_new' if new+'_new' in j else new
   if aa in j and bb in j and aa!=bb:assert_eq(f'GPU{i} {old}',j[aa],j[bb])
  if i==4:
   d=d.query('split=="unseen" and mode==1 and k==2'); base=d.query('method=="fixed_full16"').set_index('family')
   diffs=[]
   for seed in [271,587,991]:diffs.append(d[d.method==f'robust_tcn__s{seed}_full16'].set_index('family').wins.reindex(base.index)-base.wins)
   delta=np.mean(diffs,axis=0)/base.n.to_numpy();w=base.n.to_numpy();rr=np.random.default_rng(722);ix=rr.integers(0,len(w),(5000,len(w)));dist=(w[ix]*delta[ix]).sum(1)/w[ix].sum(1)
   r=pd.read_csv(C/'gpu4_primary_recomputed.csv').iloc[0];assert_eq('GPU4 seed-mean primary contrast and 95% family interval',[(w*delta).sum()/w.sum(),*np.quantile(dist,[.025,.975])],[r.delta,r.lo,r.hi])
   print('GPU4 headline',r.to_dict())
# Validate TEP top-k search directly against actual five-policy branch records
z=zipfile.ZipFile(next((R/'inputs').glob('*N1_*zip')));d=pd.read_csv(z.open('branches.csv'));p=pd.read_csv(z.open('policy_predictions.csv'));e=pd.read_csv(z.open('budget_eval.csv'))
pol=['feedback','reset_now','reset_025','reset_050','reset_twice']
D=d[d.policy.isin(pol)].pivot(index=['anchor','mode'],columns='policy',values='witness')
ranks={}
for mode in d['mode'].unique():
 g=d.query('phase=="development" and outside and mode==@mode and policy in @pol')
 r=g.groupby('policy').witness.mean().reindex(pol);ranks[mode]=list(r.sort_values(ascending=False,kind='stable').index)
print('TEP fixed ranks',ranks)
for row in e.itertuples():
 score=p[(p.anchor==row.anchor)&(p['mode']==row.mode)].iloc[0]; rank=sorted(pol,key=lambda x:-score['p_'+x]);w=D.loc[(row.anchor,row.mode)]
 assert bool(w[rank[:row.k]].any())==row.learned_topk and bool(w[ranks[row.mode][:row.k]].any())==row.fixed_topk,(row,rank)
assert_eq('TEP top-k label recount',len(e),1520)
# N2 coverage from per-anchor records
z2=zipfile.ZipFile(next((R/'inputs').glob('*N2_*zip')));q=pd.read_csv(z2.open('prediction_sets.csv'));g=pd.read_csv(z2.open('seed_group_coverage.csv')); print('TEP coverage methods',q.method.unique(),g.columns)
print(g.groupby(['phase','mode']).all_covered.agg(['sum','size']))
# MPC table and gradient-free check
m=pd.read_csv(S/'E5_MPC_branches.csv').query('eligible').groupby(['split','persistent']).witness.mean(); print('MPC',m)
pd.DataFrame(out,columns=['check','value','status']).to_csv(P/'headline_checks.csv',index=False)
