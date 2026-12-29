import os,zipfile,glob,hashlib,json,pandas as pd,numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
root=Path(__file__).parent
rng=np.random.default_rng(20261229)
checks=[]; effects=[]; metrics=[]
for i in range(1,5):
 archive_dir=Path(os.environ.get('RECOVER_GPU_ARCHIVES',root.parent/'inputs/gpu')); p=sorted(archive_dir.glob(f'*GPU{i}_*evidence.zip'))[-1]; z=zipfile.ZipFile(p); manifest=json.loads(z.read('sha256.json')); assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items()); checks.append({'experiment':i,'verified_files':len(manifest),'archive_sha256':hashlib.sha256(Path(p).read_bytes()).hexdigest()})
 if i==1:
  d=pd.read_csv(z.open('predictions.csv'))
  for keys,g in d.groupby(['method','split','mode']):
   metrics.append(dict(zip(['method','split','mode'],keys),n=len(g),auroc=roc_auc_score(g.y,g.probability),ap=average_precision_score(g.y,g.probability),brier=brier_score_loss(g.y,g.probability)))
  pd.DataFrame(metrics).to_csv(root/'recomputed_mining.csv',index=False); continue
 n='budget_per_episode.csv' if i==2 else 'per_episode.csv.gz'; parts=[]
 for d in pd.read_csv(z.open(n),compression='gzip' if i>2 else None,chunksize=250000):
  assert ((d.witness<=d.oracle)&(d.queries<=d.k)&(d.queries>=1)).all()
  g=d.groupby(['split','method','mode','k','family']).agg(n=('witness','size'),wins=('witness','sum'),queries=('queries','sum'),oracle=('oracle','sum')).reset_index(); parts.append(g)
 f=pd.concat(parts).groupby(['split','method','mode','k','family'],as_index=False).sum(); f.to_csv(root/f'gpu{i}_family_recomputed.csv',index=False)
 base='fixed_dev' if i==2 else 'fixed_full16'
 for (mode,k),g in f[f.split=='unseen'].groupby(['mode','k']):
  b=g[g.method==base].set_index('family');
  for method,a in g.groupby('method'):
   if method==base: continue
   a=a.set_index('family').reindex(b.index); assert (a.n==b.n).all(); diff=(a.wins-b.wins).to_numpy(); count=b.n.to_numpy(); idx=rng.integers(0,len(b),size=(5000,len(b))); boot=diff[idx].sum(1)/count[idx].sum(1); effects.append(dict(experiment=i,mode=mode,k=k,method=method,baseline=base,n=int(count.sum()),families=len(b),delta=diff.sum()/count.sum(),macro_delta=np.mean(diff/count),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),family_wins=int((diff>0).sum()),family_losses=int((diff<0).sum()),family_ties=int((diff==0).sum())))
pd.DataFrame(checks).to_csv(root/'integrity.csv',index=False); pd.DataFrame(effects).to_csv(root/'family_effects.csv',index=False)
print(pd.DataFrame(checks).to_string(index=False)); print(pd.DataFrame(effects).query('mode==1 and k==2 and experiment>=3').to_string(index=False))
