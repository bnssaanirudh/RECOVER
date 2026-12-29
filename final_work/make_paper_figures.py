import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import io,zipfile,glob,json,hashlib
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;R=P.parent;O=P/'manuscript/figures';O.mkdir(parents=True,exist_ok=True);D=P/'consolidated';D.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160,'pdf.fonttype':42,'ps.fonttype':42})
c=['#24507d','#b54c42','#999999','#2d8055','#372f49']
def save(fig,name):
 fig.savefig(O/(name+'.pdf'),bbox_inches='tight');fig.savefig(O/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
def ztable(path,name):
 with zipfile.ZipFile(path) as z:return pd.read_csv(io.BytesIO(z.read(name)))
n1=R/'inputs/RECOVER_MTS_N1_02c9eae19bed87f5_evidence.zip';n2=R/'inputs/RECOVER_MTS_N2_995272db370790b8_evidence.zip'
b=ztable(n1,'budget_summary.csv')
fig,ax=plt.subplots(1,2,figsize=(7.4,3.0),sharey=True,layout='constrained')
for aa,phase in zip(ax,['test_seen','test_unseen']):
 for mode,ls in [('cleared','-'),('persistent','--')]:
  q=b[(b.phase==phase)&(b['mode']==mode)]
  aa.plot(q.k,q.learned_rate,'o'+ls,color=c[1],label='Learned / '+mode)
  aa.plot(q.k,q.fixed_rate,'s'+ls,color=c[0],label='Development-fixed / '+mode)
 aa.set_title(phase.replace('test_','').capitalize()+' faults');aa.set_xticks([1,2,3,5]);aa.set_ylim(0,1);aa.set_xlabel('Maximum queries');aa.grid(alpha=.2)
ax[0].set_ylabel('Witness yield');ax[1].legend(fontsize=7,loc='upper left');save(fig,'tep_budgets')
# GPU1 transfer and GPU3/GPU4 primary comparison in one figure.
m=pd.read_csv(R/'inputs/recover_cpu_audit/recomputed_mining.csv');f=pd.read_csv(R/'inputs/recover_cpu_audit/family_effects.csv')
fig,ax=plt.subplots(1,2,figsize=(7.4,3.5),layout='constrained')
p=m[m['mode']==1].pivot(index='method',columns='split',values='auroc').reindex(['static_logistic','mlp','gru','tcn','transformer'])
x=np.arange(len(p));ax[0].bar(x-.18,p.seen,width=.36,color=c[0],label='Seen');ax[0].bar(x+.18,p.unseen,width=.36,color=c[1],label='Unseen');ax[0].set_xticks(x,['Logistic','MLP','GRU','TCN','Transformer'],rotation=25,ha='right');ax[0].set_ylim(.5,1);ax[0].set_ylabel('AUROC');ax[0].set_title('Persistent-fault mining');ax[0].legend(fontsize=8)
q=f[(f['mode']==1)&(f.k==2)&(((f.experiment==3)&(f.method=='robust_tcn_full16'))|((f.experiment==4)&f.method.str.startswith('robust_tcn__')))].copy()
gpu4=pd.read_csv(R/'inputs/recover_cpu_audit/gpu4_seed_average_family_effect.csv')
w=gpu4.n.to_numpy();d=gpu4.mean_seed_delta.to_numpy();rr=np.random.default_rng(722);ix=rr.integers(0,len(w),(5000,len(w)));dist=(w[ix]*d[ix]).sum(1)/w[ix].sum(1);mean=(w*d).sum()/w.sum();lo,hi=np.quantile(dist,[.025,.975])
new=pd.DataFrame([dict(experiment=4,method='seed mean',delta=mean,lo=lo,hi=hi,n=w.sum(),families=len(w))]);new.to_csv(D/'gpu4_primary_recomputed.csv',index=False)
q=pd.concat([q,new],ignore_index=True)
labels=['GPU3','GPU4 / 271','GPU4 / 587','GPU4 / 991','GPU4 / mean']
ax[1].errorbar(100*q.delta,np.arange(len(q)),xerr=[100*(q.delta-q.lo),100*(q.hi-q.delta)],fmt='o',color=c[4],capsize=3);ax[1].axvline(0,c='gray',ls='--');ax[1].set_yticks(np.arange(len(q)),labels);ax[1].invert_yaxis();ax[1].set_xlabel('Yield difference (percentage points)');ax[1].set_title('Unseen persistent, budget 2');ax[1].grid(axis='x',alpha=.2);save(fig,'synthetic_transfer')
# four-tank clean, feedback noise and adaptive gain search
b=pd.read_csv(R/'stage/results/E4_E5_budget_metrics.csv');b=b[(b.condition=='clean')&(b.budget==2)]
mp=pd.read_csv(R/'stage/results/E5_MPC_branches.csv');g=pd.read_csv(P/'gradient_free/seed_summary.csv')
fig,ax=plt.subplots(1,2,figsize=(7.4,3.25),layout='constrained')
for i,(method,label) in enumerate([('dev_greedy','Fixed'),('logistic','Logistic'),('random_expected','Random'),('finite_pool_oracle','Oracle')]):
 q=b[b.method==method].sort_values(['split','persistent']);ax[0].bar(np.arange(4)+(i-1.5)*.18,q.rate,width=.17,color=c[i],label=label)
q=mp[mp.eligible].groupby(['split','persistent']).witness.mean().sort_index();ax[0].scatter(np.arange(4),q,marker='D',color='black',s=20,label='MPC (1 query)',zorder=5)
ax[0].set_xticks(np.arange(4),['Interp.\ncleared','Interp.\npersistent','Shift\ncleared','Shift\npersistent']);ax[0].set_ylim(0,1.05);ax[0].set_ylabel('Witness yield');ax[0].set_title('Finite portfolio ($B=2$)');ax[0].legend(fontsize=7,ncol=2,loc='lower left')
for mode,ls in [(False,'-'),(True,'--')]:
 for method,color in [('uniform_random',c[0]),('adaptive_perturb',c[1])]:
  q=g[(g.split=='test_shift')&(g.persistent==mode)&(g.method==method)].groupby('query')['mean'].mean()
  ax[1].plot(q.index,q,'o'+ls,color=color,label=f"{'Random' if method=='uniform_random' else 'Adaptive'} / {'persist.' if mode else 'cleared'}")
ax[1].set_ylim(0,1.05);ax[1].set_title('Continuous PI search: valve shift');ax[1].set_xlabel('Simulation queries');ax[1].set_ylabel('Witness yield');ax[1].legend(fontsize=7);save(fig,'tank_selection')
l=pd.read_csv(R/'stage/results/E4_closedloop_summary.csv');s=pd.read_csv(R/'stage/results/E3_tank_sensitivity.csv')
fig,ax=plt.subplots(1,2,figsize=(7.4,3.1),layout='constrained')
m=l[(l.split=='test_shift')&(l.persistent==True)&(l.policy=='LQI_light')&(l.missing==0)&(~l.outage)].sort_values('noise_cm');ax[0].plot(m.noise_cm,m.witness_rate,'o-',c=c[0]);ax[0].set_xlabel('Sensor noise SD (cm)');ax[0].set_ylabel('Witness yield');ax[0].set_ylim(0,1);ax[0].set_title('Persistent valve shift / LQI');ax[0].grid(alpha=.2)
q=s[(s.split=='test_shift')&(s.persistent==True)&(s.policy=='LQI_light')&(s.dwell==30)].pivot(index='tolerance',columns='horizon',values='rate')
im=ax[1].imshow(q.values,aspect='auto',vmin=0,vmax=1,cmap='Blues');ax[1].set_yticks(range(len(q)),list(q.index));ax[1].set_xticks(range(len(q.columns)),list(q.columns));ax[1].set_xlabel('Recovery horizon (s)');ax[1].set_ylabel('Tolerance (cm)');ax[1].set_title('30 s dwell / 480 s validity')
for i in range(len(q)):
 for j in range(len(q.columns)):ax[1].text(j,i,f'{q.iloc[i,j]:.2f}',ha='center',va='center',color='white' if q.iloc[i,j]>.6 else 'black')
fig.colorbar(im,ax=ax[1],shrink=.8);save(fig,'tank_robustness')
# record all archival identities, source file hashes and summaries.
rawdir=Path(os.getenv('RECOVER_GPU_ARCHIVES',str(R/'inputs/gpu')))
inputs=[n1,n2,R/'inputs/RECOVER_MTS_V3_TEP_Research_and_Evidence.zip']
inputs.extend(x for x in [R/'RECOVER_MTS_CPU_Final_Robustness_Evidence.zip',R/'RECOVER_MTS_CPU_Consolidated_Audit.zip'] if x.exists())
for i in range(1,5):
 inputs.extend(x for x in sorted(rawdir.glob(f'*GPU{i}_*evidence.zip')) if '(1)' not in x.name)
if len(inputs)<7: print('GPU archives not all supplied; figures still use included audited summary records.')
receipts=[]
for x in inputs:
 h=hashlib.sha256(x.read_bytes()).hexdigest()
 with zipfile.ZipFile(x) as z:
  manifest_name='sha256.json' if 'sha256.json' in z.namelist() else 'files_sha256.json' if 'files_sha256.json' in z.namelist() else None
  count=0
  if manifest_name:
   mm=json.loads(z.read(manifest_name));assert all(hashlib.sha256(z.read(n)).hexdigest()==v for n,v in mm.items());count=len(mm)
  receipts.append(dict(name=x.name,bytes=x.stat().st_size,sha256=h,verified_manifest_members=count))
  if 'GPU' in x.name:
   dest=D/x.name.split('_evidence.zip')[0];dest.mkdir(exist_ok=True)
   for n in z.namelist():
    if (n.endswith('.json') or n.endswith('.csv')) and z.getinfo(n).file_size<5_000_000:
     (dest/n).write_bytes(z.read(n))
pd.DataFrame(receipts).to_csv(D/'archive_index_rechecked.csv',index=False)
print('GPU4 seed-average weighted effect',mean,lo,hi)
