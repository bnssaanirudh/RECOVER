# Use a CUDA GPU runtime (T4 is sufficient; L4/A100 faster). Default paper profile.
import os,sys,importlib.util,subprocess
os.environ.setdefault('RECOVER_GPU_PROFILE','paper')
# Mount your Drive manually, then uncomment and set the persistent folder:
# os.environ['RECOVER_GPU_ROOT']='/content/drive/MyDrive/RECOVER_MTS_GPU'
# Never install a CPU-only torch wheel on a GPU runtime.
if importlib.util.find_spec('torch') is None:raise RuntimeError('Use a PyTorch CUDA-capable Colab/runtime')
missing=[p for p,m in [('numpy','numpy'),('pandas','pandas'),('scikit-learn','sklearn'),('matplotlib','matplotlib')] if importlib.util.find_spec(m) is None]
if missing:subprocess.check_call([sys.executable,'-m','pip','install',*missing])
import torch
assert hasattr(torch,'amp') and hasattr(torch.amp,'GradScaler'), 'Use PyTorch 2.4 or newer'
print(torch.__version__, torch.cuda.is_available())

GEN_SHA='e3de8ace58c57230046dc97068209facbda536f027b3a21bc6d50c244ced78d8'
TASK_SHA='5db62c769dedfcb689b9541fc183e0d5490618f0a2fa556d9bd128c88fc035b8'
import os,json,hashlib,time,math,zipfile,tempfile,platform,random
from pathlib import Path
import numpy as np,pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
PROFILE=os.environ.get('RECOVER_GPU_PROFILE','paper')
assert PROFILE in ('paper','smoke')
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if PROFILE=='paper' and DEVICE.type!='cuda':raise RuntimeError('Select a CUDA GPU runtime for paper profile; smoke may use CPU')
torch.set_num_threads(1)
torch.manual_seed(431);np.random.seed(431);random.seed(431)
# Deterministic requested; exact reproducibility still depends on CUDA/driver/hardware.
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
torch.backends.cuda.matmul.allow_tf32=False
ROOT=Path(os.environ.get('RECOVER_GPU_ROOT','/content/RECOVER_MTS_GPU' if Path('/content').exists() else str(Path.cwd()/'RECOVER_MTS_GPU')))/PROFILE
ROOT.mkdir(parents=True,exist_ok=True)
def canon(x):return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()
def atomic(p,b):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 fd,tmp=tempfile.mkstemp(dir=p.parent,prefix=p.name+'.')
 try:
  with os.fdopen(fd,'wb') as f:f.write(b);f.flush();os.fsync(f.fileno())
  os.replace(tmp,p)
 finally:
  if os.path.exists(tmp):os.unlink(tmp)
def js(p,x):atomic(p,canon(x))
def csv(p,x):atomic(p,x.to_csv(index=False).encode())
def save_tensor(p,x):
 p=Path(p);tmp=p.with_suffix('.tmp');torch.save(x,tmp);os.replace(tmp,p)
def pack(root,files,output):
 root=Path(root);files=sorted(set(files));js(root/'sha256.json',{x:digest(root/x) for x in files})
 tmp=Path(output).with_suffix('.tmp')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
  for x in files+['sha256.json']:z.write(root/x,x)
 with zipfile.ZipFile(tmp) as z:
  assert z.testzip() is None
  for x,h in json.loads(z.read('sha256.json')).items():assert hashlib.sha256(z.read(x)).hexdigest()==h
 os.replace(tmp,output);print('Evidence:',output)
def metric(y,p):
 y=np.asarray(y);p=np.asarray(p)
 return dict(n=len(y),positive=int(y.sum()),auroc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else np.nan,ap=float(average_precision_score(y,p)) if len(np.unique(y))==2 else np.nan,brier=float(brier_score_loss(y,p))) if len(y) else dict(n=0,positive=0,auroc=np.nan,ap=np.nan,brier=np.nan)
def auc_boot(y,p,groups=None,B=300):
 # Independent episode-level Monte Carlo uncertainty conditional on fixed simulator families.
 rng=np.random.default_rng(2345);y=np.asarray(y);p=np.asarray(p)
 vals=[]
 if len(y)<2:return (np.nan,np.nan,0)
 for _ in range(B):
  i=rng.integers(len(y),size=len(y))
  if len(np.unique(y[i]))==2:vals.append(roc_auc_score(y[i],p[i]))
 return (*np.quantile(vals,[.025,.975]),len(vals)) if vals else (np.nan,np.nan,0)
print('Device',DEVICE,torch.__version__,'profile',PROFILE)

# This is a new artificial 16-state dynamical family, not a TEP emulator.
D=16;U=6;HIST=48;HORIZON=24;DWELL=8
SAFETY=2.5;TARGET=.30;SLEW=.30
# Feedback gains and estimated drift compensation (frozen before test).
POL=[(0.,0.),(1.,0.),(2.,0.),(4.,0.),(8.,0.),(2.,2.),(4.,4.),(8.,6.)]
K=len(POL);N_FAM=12
SIZES={'train':98304,'validation':8192,'calibration':8192,'seen':16384,'unseen':16384} if PROFILE=='paper' else {'train':384,'validation':96,'calibration':96,'seen':96,'unseen':96}
SPLIT_SEED={'train':51001,'validation':52001,'calibration':53001,'seen':54001,'unseen':55001}
CFG=dict(schema='recover_mts_gpu_synthetic_v1',generator_sha=GEN_SHA,profile=PROFILE,device=str(DEVICE),torch=torch.__version__,gpu=torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else platform.machine(),sizes=SIZES,seeds=SPLIT_SEED,d=D,u=U,history=HIST,horizon=HORIZON,dwell=DWELL,safety=SAFETY,target=TARGET,slew=SLEW,policies=POL,train_families=list(range(8)),unseen_families=list(range(8,12)),chunk=1024)
DATA_ID=hashlib.sha256(canon(CFG)).hexdigest()[:16];DATA=ROOT/('data_'+DATA_ID);DATA.mkdir(exist_ok=True);js(DATA/'protocol.json',CFG)
def gen(seed,device=DEVICE):return torch.Generator(device=device).manual_seed(seed)
g=gen(15973,'cpu')
# Fixed family matrices; diagonally dominant contraction (max absolute row sum < 1).
A=torch.eye(D).repeat(N_FAM,1,1)*torch.linspace(.91,.985,N_FAM)[:,None,None]
for j in range(D):A[:,j,(j+1)%D]=.012
A+=.012*torch.randn(N_FAM,D,D,generator=g)/math.sqrt(D)
# Enforce known bound for this artificial model. No implication for TEP.
A=A*(.995/A.abs().sum(-1).amax(-1)).clamp(max=1)[:,None,None]
B=torch.randn(N_FAM,D,U,generator=g)
B=.32*B/B.norm(dim=1,keepdim=True).clamp_min(1e-6)
A=A.to(DEVICE);B=B.to(DEVICE)
def dyn(x,u,aa,bb,drift,eps):
 return torch.einsum('bij,bkj->bki',aa,x)+torch.einsum('bij,bkj->bki',bb,u)+.025*torch.tanh(x*torch.roll(x,1,-1))+drift+eps
@torch.no_grad()
def episode_batch(split,n,offset):
 # Same chunk seed for each fixed split/offset. Randomness independent across episodes.
 rg=gen(SPLIT_SEED[split]*100000+offset)
 low,high=(8,12) if split=='unseen' else (0,8)
 fam=torch.randint(low,high,(n,),device=DEVICE,generator=rg)
 aa=A[fam];bb=B[fam]
 severity=torch.rand(n,1,device=DEVICE,generator=rg)*.13+.015
 # Blend controllable and non-controllable random directions; no hidden family in predictor.
 v=torch.randn(n,D,device=DEVICE,generator=rg)
 c=torch.randn(n,U,device=DEVICE,generator=rg)
 vc=torch.einsum('bij,bj->bi',bb,c)
 mix=torch.rand(n,1,device=DEVICE,generator=rg)
 v=(1-mix)*v/v.norm(dim=-1,keepdim=True).clamp_min(1e-6)+mix*vc/vc.norm(dim=-1,keepdim=True).clamp_min(1e-6)
 fault=severity*v/v.abs().amax(-1,keepdim=True).clamp_min(1e-6)
 onset=torch.randint(12,39,(n,),device=DEVICE,generator=rg)
 x=torch.randn(n,1,D,device=DEVICE,generator=rg)*.08
 prev=torch.zeros(n,1,U,device=DEVICE);hist=[];preok=torch.ones(n,dtype=torch.bool,device=DEVICE)
 for t in range(HIST):
  # Exogenous pre-anchor fault; nominal zero action in standardized synthetic coordinates.
  d=fault[:,None,:]*(t>=onset)[:,None,None]
  x=dyn(x,prev,aa,bb,d,.018*torch.randn(n,1,D,device=DEVICE,generator=rg))
  preok &= (x.abs().amax((1,2))<=SAFETY)&torch.isfinite(x).all((1,2))
  hist.append(x[:,0].clone())
 hist=torch.stack(hist,1)
 outside=hist[:,-1].abs().amax(-1)>TARGET
 # Fault estimate computed only from history, not true fault or production data.
 dr=(hist[:,1:]-torch.einsum('bij,btj->bti',aa,hist[:,:-1])-.025*torch.tanh(hist[:,:-1]*torch.roll(hist[:,:-1],1,-1)))[:,-8:].mean(1)
 gains=torch.tensor(POL,device=DEVICE,dtype=torch.float32)
 eps=.018*torch.randn(n,HORIZON,1,D,device=DEVICE,generator=rg)
 labels=[];safe_list=[]
 for mode in (0,1): # 0 cleared, 1 persistent; shared exact exogenous noise.
  x=hist[:,-1,None,:].expand(-1,K,-1).clone();u=torch.zeros(n,K,U,device=DEVICE)
  safe=torch.ones(n,K,dtype=torch.bool,device=DEVICE);dwell=safe.clone()
  for t in range(HORIZON):
   cmd=-gains[None,:,0,None]*torch.einsum('bdu,bkd->bku',bb,x)-gains[None,:,1,None]*torch.einsum('bdu,bd->bu',bb,dr)[:,None,:]
   cmd=cmd.clamp(-1,1);next_u=u+(cmd-u).clamp(-SLEW,SLEW)
   actuator=(next_u.abs().amax(-1)<=1+1e-6)&((next_u-u).abs().amax(-1)<=SLEW+1e-6)
   x=dyn(x,next_u,aa,bb,mode*fault[:,None,:],eps[:,t]);u=next_u
   safe &= actuator&(x.abs().amax(-1)<=SAFETY)&torch.isfinite(x).all(-1)
   if t>=HORIZON-DWELL:dwell &= x.abs().amax(-1)<=TARGET
  labels.append(safe&dwell&preok[:,None]&outside[:,None]);safe_list.append(safe)
 eligible=preok&outside
 return dict(x=hist[eligible].cpu(),y=torch.stack(labels,1)[eligible].cpu(),safe=torch.stack(safe_list,1)[eligible].cpu(),family=fam[eligible].cpu(),id=(torch.arange(offset,offset+n,device=DEVICE)+SPLIT_SEED[split]*1000000)[eligible].cpu(),counts=[n,int(preok.sum()),int(eligible.sum())])
def load_split(split):
 p=DATA/(split+'.pt');receipt=p.with_suffix('.json')
 if p.exists() and receipt.exists():
  r=json.loads(receipt.read_text())
  if r['data_id']!=DATA_ID or r['sha256']!=digest(p):raise RuntimeError('Corrupt cache '+split)
  return torch.load(p,map_location='cpu',weights_only=True)
 # Per-chunk atomic receipt allows recovery. Chunk sizes and seeds frozen in config.
 folder=DATA/(split+'_shards');folder.mkdir(exist_ok=True)
 chunks=[]
 for offset in range(0,SIZES[split],CFG['chunk']):
  q=folder/(str(offset)+'.pt');j=q.with_suffix('.json')
  if q.exists() and j.exists():
   r=json.loads(j.read_text())
   if r['data_id']!=DATA_ID or r['sha256']!=digest(q):raise RuntimeError('Corrupt chunk '+str(q))
   z=torch.load(q,map_location='cpu',weights_only=True)
  else:
   z=episode_batch(split,min(CFG['chunk'],SIZES[split]-offset),offset);save_tensor(q,z);js(j,dict(data_id=DATA_ID,sha256=digest(q)))
  chunks.append(z)
 out={k:torch.cat([z[k] for z in chunks]) for k in ('x','y','safe','family','id')}
 out['counts']=[sum(z['counts'][j] for z in chunks) for j in range(3)]
 assert len(out['id'])==out['counts'][2] and out['id'].unique().numel()==len(out['id'])
 assert not (out['y']&~out['safe']).any()
 assert torch.isfinite(out['x']).all()
 save_tensor(p,out);js(receipt,dict(data_id=DATA_ID,sha256=digest(p),counts=out['counts']))
 return out
# Preflight: deterministic same-backend replay, exact candidate shape and target/path rules.
a=episode_batch('train',32,999999);b=episode_batch('train',32,999999)
assert all(torch.equal(a[k],b[k]) for k in ('x','y','safe','family','id'))
assert a['y'].shape[1:]==(2,K)
DS={s:load_split(s) for s in SIZES}
IDSETS={k:set(v['id'].tolist()) for k,v in DS.items()}
for i,k in enumerate(IDSETS):
 for j in list(IDSETS)[i+1:]:assert not IDSETS[k]&IDSETS[j]
assert set(DS['unseen']['family'].tolist()).isdisjoint(set(DS['train']['family'].tolist()))
assert all(len(z['x'])>0 for z in DS.values())
print('Data',DATA_ID,[(s,z['counts'],z['y'].any(-1).float().mean(0).tolist()) for s,z in DS.items()])

# Train normalization only; no leakage from calibration or evaluation.
MU=DS['train']['x'].mean((0,1));SD=DS['train']['x'].std((0,1)).clamp_min(1e-5)
def normalize(x):return (x-MU)/SD
def stats(x):
 return torch.cat([x[:,-1],x.mean(1),x.std(1),x[:,-1]-x[:,0]],-1)
class Encoder(nn.Module):
 def __init__(self,kind,out):
  super().__init__();self.kind=kind;w=64
  if kind=='mlp':self.enc=nn.Sequential(nn.Linear(4*D,128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,w),nn.GELU())
  elif kind=='gru':self.enc=nn.GRU(D,w,2,batch_first=True,dropout=.1)
  elif kind=='tcn':
   layers=[]
   for i,d in enumerate((1,2,4,8)):
    layers += [nn.Conv1d(D if i==0 else w,w,3,padding=d,dilation=d),nn.GroupNorm(8,w),nn.GELU()]
   self.enc=nn.Sequential(*layers)
  elif kind=='transformer':
   self.proj=nn.Linear(D,w);self.pos=nn.Parameter(torch.randn(HIST,w)*.02)
   self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(w,4,128,dropout=.1,batch_first=True,norm_first=True),2)
  else:raise ValueError(kind)
  self.head=nn.Linear(w,out)
 def forward(self,x):
  if self.kind=='mlp':z=self.enc(stats(x))
  elif self.kind=='gru':z=self.enc(x)[0][:,-1]
  elif self.kind=='tcn':z=self.enc(x.transpose(1,2)).mean(-1)
  else:z=self.enc(self.proj(x)+self.pos[None]).mean(1)
  return self.head(z)
EPOCHS=12 if PROFILE=='paper' else 2
BATCH=256 if PROFILE=='paper' else 32
def objective(logit,y,rank=False):
 loss=nn.functional.binary_cross_entropy_with_logits(logit,y)
 if rank:
  z=logit.reshape(-1,2,K);t=y.reshape(-1,2,K)
  mask=t[:,:,:,None]*(1-t[:,:,None,:])
  # Within-anchor positive candidate vs negative candidate ranking.
  loss=loss+0.5*(nn.functional.softplus(-(z[:,:,:,None]-z[:,:,None,:]))*mask).sum()/mask.sum().clamp_min(1)
 return loss
def y_for(s,task):
 y=DS[s]['y'].float()
 return y.any(-1).float() if task=='binary' else y.reshape(-1,2*K)
def predict(model,s):
 x=DS[s]['x'];model.eval();out=[]
 with torch.no_grad():
  for i in range(0,len(x),BATCH):
   out.append(torch.sigmoid(model(normalize(x[i:i+BATCH]).to(DEVICE))).float().cpu())
 return torch.cat(out)
def train(kind,task,rank=False):
 name=f'{task}_{kind}_{"pair" if rank else "bce"}';cp=OUT/(name+'.pt');rp=cp.with_suffix('.json')
 torch.manual_seed(4401);model=Encoder(kind,2 if task=='binary' else 2*K).to(DEVICE)
 opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
 scaler=torch.amp.GradScaler('cuda',enabled=DEVICE.type=='cuda')
 start=0;best=float('inf');best_state=None;logs=[]
 if cp.exists() and rp.exists():
  rec=json.loads(rp.read_text())
  if rec['run_id']!=RUN or rec['sha256']!=digest(cp):raise RuntimeError('Corrupt checkpoint '+name)
  ck=torch.load(cp,map_location='cpu',weights_only=True)
  model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler']);start=ck['epoch']+1;best=ck['best'];best_state=ck['best_state'];logs=ck['logs']
 x=DS['train']['x'];y=y_for('train',task)
 for ep in range(start,EPOCHS):
  # Epoch-specific RNG streams make completed epoch resume repeatable on same backend.
  torch.manual_seed(8900+ep)
  perm=torch.randperm(len(x),generator=torch.Generator().manual_seed(6300+ep));model.train();t=time.perf_counter();losses=[]
  for ix in perm.split(BATCH):
   xb=normalize(x[ix]).to(DEVICE);yb=y[ix].to(DEVICE)
   opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type=DEVICE.type,dtype=torch.float16,enabled=DEVICE.type=='cuda'):
    l=objective(model(xb),yb,rank)
   if not torch.isfinite(l):raise RuntimeError('Nonfinite training loss')
   scaler.scale(l).backward();scaler.unscale_(opt);nn.utils.clip_grad_norm_(model.parameters(),1.0);scaler.step(opt);scaler.update()
   losses.append(float(l.detach()))
  pp=predict(model,'validation');yy=y_for('validation',task)
  val=float(nn.functional.binary_cross_entropy(pp.clamp(1e-6,1-1e-6),yy))
  if val<best:best=val;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
  logs.append(dict(epoch=ep+1,train_loss=float(np.mean(losses)),validation_bce=val,seconds=time.perf_counter()-t))
  save_tensor(cp,dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},optimizer=opt.state_dict(),scaler=scaler.state_dict(),epoch=ep,best=best,best_state=best_state,logs=logs))
  js(rp,dict(run_id=RUN,sha256=digest(cp)))
  print(name,'epoch',ep+1,'validation BCE',round(val,5),flush=True)
 model.load_state_dict(best_state);csv(OUT/(name+'_training.csv'),pd.DataFrame(logs));return model
def static_fit(task):
 x=stats(normalize(DS['train']['x'])).numpy();y=y_for('train',task).numpy()
 models=[]
 for j in range(y.shape[1]):
  if len(np.unique(y[:,j]))<2:models.append(float(y[:,j].mean()))
  else:
   m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=400))
   m.fit(x,y[:,j]);models.append(m)
 def pred(split):
  z=stats(normalize(DS[split]['x'])).numpy()
  return np.column_stack([np.full(len(z),m) if isinstance(m,float) else m.predict_proba(z)[:,1] for m in models])
 return pred

# Candidate-policy ranking, not binary mining; fixed exact simulator branches generated before training.
# A selected branch is counted only if the cached true simulator evaluation verifies its witness.
RUN=hashlib.sha256(canon(dict(data=DATA_ID,code=TASK_SHA,epochs=EPOCHS,batch=BATCH,task='ranking'))).hexdigest()[:16]
OUT=ROOT/('gpu2_'+RUN);OUT.mkdir(exist_ok=True)
js(OUT/'run.json',dict(run_id=RUN,data_id=DATA_ID,task_sha=TASK_SHA,profile=PROFILE,epochs=EPOCHS,batch=BATCH,device=str(DEVICE)))
base=static_fit('ranking')
rankers={'static_logistic':{s:base(s).reshape(-1,2,K) for s in ('seen','unseen')}}
for name,kind,pair in [('tcn_bce','tcn',False),('tcn_pairwise','tcn',True),('transformer_pairwise','transformer',True)]:
 model=train(kind,'ranking',pair);rankers[name]={s:predict(model,s).numpy().reshape(-1,2,K) for s in ('seen','unseen')}
# Fixed development-only policy frequency order and randomized comparator.
freq=DS['train']['y'].float().mean(0).numpy()
records=[];detail=[]
for split in ('seen','unseen'):
 y=DS[split]['y'].numpy();safe=DS[split]['safe'].numpy();fam=DS[split]['family'].numpy();ids=DS[split]['id'].numpy();n=len(y)
 rng=np.random.default_rng(1139)
 orders={'random':np.argsort(rng.random((n,2,K)),axis=-1),'fixed_dev':np.broadcast_to(np.argsort(-freq,axis=-1,kind='stable'),(n,2,K))}
 for name,pp in rankers.items():orders[name]=np.argsort(-pp[split],axis=-1,kind='stable')
 for name,order in orders.items():
  ranked=np.take_along_axis(y,order,-1);rank_safe=np.take_along_axis(safe,order,-1)
  for mode in range(2):
   oracle=y[:,mode].any(-1)
   for k in (1,2,4,8):
    found=ranked[:,mode,:k].any(-1)
    # Stop querying at first witness; all unsuccessful queries consumed otherwise.
    first=np.argmax(ranked[:,mode,:k],axis=-1)+1
    queries=np.where(found,first,k)
    attempted=np.arange(k)[None,:]<queries[:,None]
    invalid=((~rank_safe[:,mode,:k])&attempted).sum(-1)
    assert np.all(found<=oracle)
    if k==K:assert np.array_equal(found,oracle)
    records.append(dict(split=split,method=name,mode=mode,k=k,n=n,witnesses=int(found.sum()),yield_rate=float(found.mean()),conditional_yield=float(found.sum()/oracle.sum()) if oracle.sum() else np.nan,oracle_rate=float(oracle.mean()),mean_queries=float(queries.mean()),invalid_attempts=int(invalid.sum())))
    for i in range(n):detail.append((split,name,int(ids[i]),int(fam[i]),mode,k,int(found[i]),int(oracle[i]),int(queries[i]),int(invalid[i])))
M=pd.DataFrame(records);csv(OUT/'budget_summary.csv',M)
DDF=pd.DataFrame(detail,columns=['split','method','episode_id','family','mode','k','witness','oracle','queries','invalid_attempts'])
csv(OUT/'budget_per_episode.csv',DDF);print(M.to_string(index=False))
# Predeclared primary ranker vs fixed-dev, paired episode bootstrap; conditional on simulated family mixture.
deltas=[]
for (split,mode,k),q in DDF[DDF.method.isin(['tcn_pairwise','fixed_dev'])].groupby(['split','mode','k']):
 x=q.pivot(index='episode_id',columns='method',values='witness');v=(x.tcn_pairwise-x.fixed_dev).to_numpy()
 rg=np.random.default_rng(832);vals=[v[rg.integers(len(v),size=len(v))].mean() for _ in range(1000 if PROFILE=='paper' else 30)]
 deltas.append(dict(split=split,mode=mode,k=k,n=len(v),delta=float(v.mean()),lo=float(np.quantile(vals,.025)),hi=float(np.quantile(vals,.975))))
csv(OUT/'paired_budget_deltas.csv',pd.DataFrame(deltas))
csv(OUT/'family_budget.csv',DDF.groupby(['split','method','family','mode','k']).agg(n=('witness','size'),yield_rate=('witness','mean'),queries=('queries','mean')).reset_index())
fig,axs=plt.subplots(1,2,figsize=(11,4),sharey=True,layout='constrained')
for ax,mode in zip(axs,[0,1]):
 q=M[(M.split=='unseen')&(M['mode']==mode)]
 for name,g in q.groupby('method'):ax.plot(g.k,g.yield_rate,marker='o',label=name)
 ax.set_title('Cleared' if mode==0 else 'Persistent');ax.set_xlabel('Candidate query cap');ax.set_ylabel('Verified witness yield');ax.set_xticks([1,2,4,8]);ax.set_ylim(0,1)
axs[1].legend(fontsize=8);fig.savefig(OUT/'budget_curves.png',dpi=180);plt.close(fig)
js(OUT/'dataset_summary.json',dict(protocol=CFG,counts={k:v['counts'] for k,v in DS.items()},eligible_witness_rates={k:v['y'].any(-1).float().mean(0).tolist() for k,v in DS.items()},claim='finite candidate witness discovery in synthetic model; no mathematical obstruction or physical safety claim'))
files=['run.json','budget_summary.csv','budget_per_episode.csv','paired_budget_deltas.csv','family_budget.csv','budget_curves.png','dataset_summary.json']+[p.name for p in OUT.glob('*_training.csv')]
pack(OUT,files,ROOT/f'RECOVER_MTS_GPU2_{RUN}_evidence.zip')
