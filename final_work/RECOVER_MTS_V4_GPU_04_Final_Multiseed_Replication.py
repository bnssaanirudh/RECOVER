import os, json, hashlib, pathlib, time, random, platform, zipfile, shutil
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PROFILE=os.environ.get('RECOVER_GPU_PROFILE','paper')
assert PROFILE in ('paper','smoke')
SMOKE=PROFILE=='smoke'
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if not SMOKE and DEVICE.type!='cuda': raise RuntimeError('Paper mode requires a GPU; enable CUDA and rerun. For a local test set RECOVER_GPU_PROFILE=smoke.')
SEED=29471
TRAIN_SEEDS=[271,587,991] if not SMOKE else [271,587,991]
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if DEVICE.type=='cuda': torch.cuda.manual_seed_all(SEED)
else: torch.set_num_threads(2)
# Moderate deterministic settings; GPU numeric differences can still occur.
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
D,A,H,T,P=8,4,20,24,16
N=32 if SMOKE else 2048
N_SEEN=16 if SMOKE else 1024
EPOCHS=2 if SMOKE else 18
BATCH=64 if SMOKE else 512
FAMILIES={'train':list(range(12)), 'validation':list(range(12,16)), 'calibration':list(range(16,20)), 'unseen':list(range(20,40)), 'seen':list(range(12))}
if SMOKE: FAMILIES={'train':[0,1,2], 'validation':[12,13], 'calibration':[16,17], 'unseen':[20,21,22], 'seen':[0,1,2]}
BUDGETS=[1,2,4,8,16]
# gain, integral, trend, slew, time ramp; first eight = core
POLICIES=[(.25,0,0,1,0),(.5,0,0,1,0),(.8,0,0,1,0),(1.1,0,0,1,0),(1.5,0,0,1,0),(.65,0,0,.15,0),(1.1,0,0,.35,0),(.85,0,.4,1,0),(.45,.12,0,1,0),(.7,.22,0,1,0),(1.,.12,0,.35,0),(.6,0,.8,.25,0),(.65,.18,.3,.3,0),(.35,.1,0,1,.9),(1.3,0,0,1,-.65),(.85,.28,.55,.5,-.3)]
CFG=dict(protocol='GPU04_independent_multiseed_v1',train_seeds=TRAIN_SEEDS,profile=PROFILE,seed=SEED,n=N,n_seen=N_SEEN,epochs=EPOCHS,batch=BATCH,D=D,A=A,H=H,T=T,policies=POLICIES,families=FAMILIES,budgets=BUDGETS,device=str(DEVICE),torch=torch.__version__,primary='unseen persistent k2 mean of robust TCN training seeds minus fixed full',invalid_penalty=.15,bootstrap_reps=2000 if not SMOKE else 100)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
RUN=digest(CFG)[:16]
ROOT=pathlib.Path(os.environ.get('RECOVER_GPU_DIR',str(pathlib.Path.cwd()/ 'recover_gpu04')))/RUN
CACHE=ROOT/'cache'; OUT=ROOT/'evidence'; CACHE.mkdir(parents=True,exist_ok=True); OUT.mkdir(exist_ok=True)
def atom_json(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(x,indent=2,sort_keys=True)); tmp.replace(p)
def valid_cache(p):
    receipt=p.with_suffix(p.suffix+'.sha256'); return p.exists() and receipt.exists() and receipt.read_text()==sha(p)
def seal(p): p.with_suffix(p.suffix+'.sha256').write_text(sha(p))
print('Run',RUN,DEVICE,torch.__version__,ROOT,'planned episodes',sum((N_SEEN if s=='seen' else N)*len(v)*2 for s,v in FAMILIES.items()))
atom_json(OUT/'protocol.json',CFG)
def family_params(f):
    g=np.random.default_rng(SEED+1009*f)
    shift=f>=20
    diag=g.uniform(.72,.90,D) if not shift else g.uniform(.80,.96,D)
    off=g.normal(0,.045 if not shift else .085,(D,D)); np.fill_diagonal(off,0)
    mat=np.diag(diag)+off
    mat*=min(1.,.97/max(abs(np.linalg.eigvals(mat))))
    b=g.normal(0,1,(D,A)); b/=np.linalg.norm(b,axis=0,keepdims=True)
    b*=g.uniform(.24,.48,A)
    nom=b+g.normal(0,.03 if not shift else .09,(D,A))
    direction=g.normal(0,1,D); direction/=np.linalg.norm(direction)
    direction/=np.sqrt(np.mean(direction**2))
    return [torch.as_tensor(v,dtype=torch.float32,device=DEVICE) for v in (mat,b,nom,direction)]
@torch.no_grad()
def generate(s,f,n):
    mat,b,nom,direction=family_params(f)
    inv=torch.linalg.pinv(nom) # [action,state]
    chunks=[]; shift=f>=20
    rng=torch.Generator(device=DEVICE); rng.manual_seed(SEED+f*100003+({'train':1,'validation':2,'calibration':3,'unseen':4,'seen':5}[s])*10000019)
    def rand(*sh): return torch.rand(sh,device=DEVICE,generator=rng)
    def normal(*sh): return torch.randn(sh,device=DEVICE,generator=rng)
    pars=torch.tensor(POLICIES,device=DEVICE,dtype=torch.float32).T[:,None,:,None]
    gain,ig,tg,slew,ramp=pars
    for mode in (0,1):
      for start in range(0,n,256):
        m=min(256,n-start)
        base=normal(m,D)*.12
        amp=(.025+rand(m,1)*(.20 if not shift else .29))
        bias=amp*(direction[None,:]+.3*normal(m,D))
        obsnoise=.018 if not shift else .045
        x=base; hist=[]
        for t in range(H):
            x=x@mat.T + bias*(.15+.85*t/(H-1)) + .025*normal(m,D)-.025*torch.tanh(x)**3
            hist.append(x+obsnoise*normal(m,D))
        hist=torch.stack(hist,1)
        eligible=x.abs().amax(1)<=2.4
        # Common random numbers across candidate branches; all policies see only noisy state.
        xx=x[:,None,:].expand(-1,P,-1).clone(); prev=hist[:,-1,None,:].expand_as(xx)
        integral=torch.zeros_like(xx); u=torch.zeros(m,P,A,device=DEVICE)
        safe=torch.ones(m,P,dtype=torch.bool,device=DEVICE); tails=[]
        for t in range(T):
            obs=xx+obsnoise*normal(m,1,D)
            integral=(.90*integral+obs).clamp(-4,4)
            err=gain*(1+ramp*t/max(1,T-1))*obs+ig*integral+tg*(obs-prev)
            target=(-(err@inv.T)).clamp(-1.,1.)
            u=u+(target-u).clamp(-slew,slew)
            xx=xx@mat.T + u@b.T + mode*bias[:,None,:] + .022*normal(m,1,D)-.025*torch.tanh(xx)**3
            safe &= xx.abs().amax(-1)<=2.4
            if t>=T-4: tails.append(xx.square().mean(-1).sqrt())
            prev=obs
        y=safe & (torch.stack(tails).amax(0)<=.32)
        ids=np.arange(start,start+m,dtype=np.int64)+mode*1000000+f*10000000+({'train':1,'validation':2,'calibration':3,'unseen':4,'seen':5}[s])*1000000000
        take=eligible.cpu().numpy()
        chunks.append(dict(X=hist.cpu().numpy()[take],Y=y.cpu().numpy()[take],unsafe=(~safe).cpu().numpy()[take],mode=np.full(m,mode,dtype=np.int8)[take],family=np.full(m,f,dtype=np.int16)[take],id=ids[take]))
    return {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
DATA={}; receipts=[]
for s,fs in FAMILIES.items():
    parts=[]; n=N_SEEN if s=='seen' else N
    for f in fs:
        p=CACHE/f'{s}_{f:02d}.npz'
        if not valid_cache(p):
            d=generate(s,f,n); tmp=p.with_suffix('.tmp.npz'); np.savez_compressed(tmp,**d); tmp.replace(p); seal(p)
        with np.load(p,allow_pickle=False) as z: d={k:z[k] for k in z.files}
        assert d['X'].shape==(len(d['id']),H,D) and d['Y'].shape==(len(d['id']),P)
        assert np.isfinite(d['X']).all() and not (d['Y'] & d['unsafe']).any()
        assert len(np.unique(d['id']))==len(d['id']) and np.all(d['family']==f)
        parts.append(d); receipts.append(dict(split=s,family=f,planned=2*n,eligible=len(d['id']),witnesses=int(d['Y'].any(1).sum()),sha256=sha(p)))
        print(s,f,len(d['id']),flush=True)
    DATA[s]={k:np.concatenate([d[k] for d in parts]) for k in parts[0]}
assert len(np.unique(np.concatenate([d['id'] for d in DATA.values()])))==sum(len(d['id']) for d in DATA.values())
for s in ('validation','calibration','unseen'): assert not set(FAMILIES[s]) & set(FAMILIES['train'])
assert len(set(FAMILIES['validation']+FAMILIES['calibration']+FAMILIES['unseen']))==sum(len(FAMILIES[s]) for s in ('validation','calibration','unseen'))
pd.DataFrame(receipts).to_csv(OUT/'family_receipts.csv',index=False)
print({s:(len(d['id']),float(d['Y'].any(1).mean()),float(d['unsafe'].mean())) for s,d in DATA.items()})
def greedy(y,ids):
    remain=list(ids); covered=np.zeros(len(y),bool); ranks=[]
    while remain:
        j=max(remain,key=lambda j:(int((y[:,j]&~covered).sum()),-j)); remain.remove(j); ranks.append(j); covered|=y[:,j]
    return np.array(ranks)
fixed8=greedy(DATA['train']['Y'],range(8)); fixed16=greedy(DATA['train']['Y'],range(P))
fixed_mode={i:greedy(DATA['train']['Y'][DATA['train']['mode']==i],range(P)) for i in (0,1)}
# Overlap diagnostics on development only, including union and XOR.
y=DATA['train']['Y']; div=[]
for i in range(P):
    for j in range(i+1,P):
        u=int((y[:,i]|y[:,j]).sum()); inter=int((y[:,i]&y[:,j]).sum()); div.append((i,j,u,inter,inter/u if u else np.nan,float((y[:,i]^y[:,j]).mean())))
pd.DataFrame(div,columns=['i','j','union','intersection','jaccard','xor_rate']).to_csv(OUT/'development_diversity.csv',index=False)
atom_json(OUT/'fixed_orders.json',{'core8':fixed8.tolist(),'full16':fixed16.tolist(),'mode0':fixed_mode[0].tolist(),'mode1':fixed_mode[1].tolist()})
mu=DATA['train']['X'].mean(axis=(0,1)); sd=DATA['train']['X'].std(axis=(0,1)).clip(.01)
np.savez(OUT/'normalization.npz',mean=mu,std=sd)
def tensors(s):
    d=DATA[s]; x=(d['X']-mu)/sd
    return TensorDataset(torch.from_numpy(x.astype('float32')),torch.from_numpy(d['mode'].astype('float32')),torch.from_numpy(np.concatenate([d['Y'],d['unsafe']],1).astype('float32')),torch.from_numpy(d['family'].astype('int64')))
class Ranker(nn.Module):
    def __init__(self,kind):
        super().__init__(); self.kind=kind
        if kind=='static': self.head=nn.Linear(D*4+1,2*P)
        else:
            self.net=nn.Sequential(nn.Conv1d(D,64,3,padding=1),nn.GELU(),nn.Conv1d(64,64,5,padding=2),nn.GELU(),nn.Conv1d(64,64,3,padding=2,dilation=2),nn.GELU())
            self.head=nn.Sequential(nn.Linear(128+1,96),nn.GELU(),nn.Dropout(.1),nn.Linear(96,2*P))
    def forward(self,x,m):
        if self.kind=='static': z=torch.cat([x[:,-1],x.mean(1),x.std(1),x[:,-1]-x[:,0]],1)
        else:
            h=self.net(x.transpose(1,2)); z=torch.cat([h.mean(-1),h[:,:,-1]],1)
        return self.head(torch.cat([z,m[:,None]],1))
def val_loss(model,loader):
    model.eval(); total=0.; count=0
    with torch.no_grad():
        for x,m,y,f in loader:
            x,m,y=x.to(DEVICE),m.to(DEVICE),y.to(DEVICE)
            total+=F.binary_cross_entropy_with_logits(model(x,m),y,reduction='sum').item(); count+=y.numel()
    return total/count
MODELS={}
for j,(kind,train_seed) in enumerate((kind,ts) for kind in ('static','tcn','robust_tcn') for ts in TRAIN_SEEDS):
    name=f'{kind}__s{train_seed}'
    torch.manual_seed(train_seed)
    if DEVICE.type=='cuda': torch.cuda.manual_seed_all(train_seed)
    model=Ranker('static' if kind=='static' else 'tcn').to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    best=float('inf'); logs=[]; best_state=None
    checkpoint=CACHE/f'{name}.pt'; logp=OUT/f'{name}_training.csv'
    train_ds=tensors('train'); val_loader=DataLoader(tensors('validation'),batch_size=BATCH,shuffle=False)
    if valid_cache(checkpoint) and valid_cache(logp):
        model.load_state_dict(torch.load(checkpoint,map_location=DEVICE,weights_only=True)); logs=pd.read_csv(logp).to_dict('records'); assert len(logs)==EPOCHS
    else:
        for ep in range(EPOCHS):
            loader=DataLoader(train_ds,batch_size=BATCH,shuffle=True,generator=torch.Generator().manual_seed(train_seed+ep*1009),pin_memory=DEVICE.type=='cuda')
            model.train(); tr=0.; n=0
            for x,m,y,f in loader:
                x,m,y,f=x.to(DEVICE),m.to(DEVICE),y.to(DEVICE),f.to(DEVICE)
                lossvec=F.binary_cross_entropy_with_logits(model(x,m),y,reduction='none').mean(1)
                if kind=='robust_tcn':
                    gl=torch.stack([lossvec[f==k].mean() for k in f.unique()]); loss=.5*gl.mean()+.5*(torch.logsumexp(5*gl,0)-np.log(len(gl)))/5
                else: loss=lossvec.mean()
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step(); tr+=loss.item()*len(x); n+=len(x)
            v=val_loss(model,val_loader); assert np.isfinite(v)
            logs.append(dict(epoch=ep+1,train_loss=tr/n,val_bce=v)); print(name,ep+1,round(v,5),flush=True)
            if v<best: best=v; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        model.load_state_dict(best_state); tmp=checkpoint.with_suffix('.tmp'); torch.save(best_state,tmp); tmp.replace(checkpoint); seal(checkpoint)
        pd.DataFrame(logs).to_csv(logp,index=False); seal(logp)
    MODELS[name]=model.eval()
@torch.no_grad()
def predict(model,s):
    out=[]
    for x,m,_,_ in DataLoader(tensors(s),batch_size=BATCH,shuffle=False): out.append(model(x.to(DEVICE),m.to(DEVICE)).sigmoid().cpu().numpy())
    return np.concatenate(out)
frames=[]; cal=[]; rng=np.random.default_rng(SEED+925)
for s in ('calibration','seen','unseen'):
    d=DATA[s]; y=d['Y']; unsafe=d['unsafe']; n=len(y); rr=np.arange(n)[:,None]
    orders={'fixed_core8':np.broadcast_to(fixed8,(n,8)), 'fixed_full16':np.broadcast_to(fixed16,(n,P)), 'random_full16':np.argsort(rng.random((n,P)),axis=1), 'fixed_mode_full16':np.stack([fixed_mode[int(m)] for m in d['mode']])}
    for name,model in MODELS.items():
        pred=predict(model,s); score=pred[:,:P]-(.15*pred[:,P:] if name.startswith('robust_tcn__') else 0)
        order=np.argsort(-score,axis=1,kind='stable'); orders[name+'_full16']=order
        # Reliability of the selected top candidate, not a claim of formal coverage.
        top=order[:,0]; prob=pred[np.arange(n),top]; actual=y[np.arange(n),top]
        for mode in (0,1):
            for bi in range(10):
                mask=(d['mode']==mode)&(np.minimum((prob*10).astype(int),9)==bi)
                if mask.any(): cal.append(dict(split=s,method=name,mode=mode,bin=bi,n=int(mask.sum()),mean_prob=float(prob[mask].mean()),observed=float(actual[mask].mean()),brier=float(np.mean((prob[mask]-actual[mask])**2))))
        np.savez_compressed(OUT/f'{s}_{name}_predictions.npz',id=d['id'],family=d['family'],mode=d['mode'],prob=pred,success=y,unsafe=unsafe,order=order)
    for name,order in orders.items():
        assert np.all(np.sort(order,axis=1)==np.arange(order.shape[1]))
        yy=y[rr,order]; uu=unsafe[rr,order]; oracle=yy.any(1)
        for k in BUDGETS:
            if k>order.shape[1]: continue
            witness=yy[:,:k].any(1); q=np.where(witness,yy[:,:k].argmax(1)+1,k)
            invalid=(uu[:,:k]&(np.arange(k)[None,:]<q[:,None])).sum(1)
            assert (q>=1).all() and (q<=k).all() and (witness<=oracle).all()
            if k==order.shape[1]: assert np.array_equal(witness,oracle)
            frames.append(pd.DataFrame(dict(split=s,method=name,episode_id=d['id'],family=d['family'],mode=d['mode'],k=k,witness=witness.astype('int8'),oracle=oracle.astype('int8'),queries=q.astype('int8'),invalid_attempts=invalid.astype('int8'))))
res=pd.concat(frames,ignore_index=True)
assert not res.duplicated(['split','method','episode_id','k']).any()
res.to_csv(OUT/'per_episode.csv.gz',index=False,compression='gzip')
pd.DataFrame(cal).to_csv(OUT/'top1_reliability.csv',index=False)
def aggregate(keys):
    a=res.groupby(keys,as_index=False).agg(n=('witness','size'),witnesses=('witness','sum'),oracle_count=('oracle','sum'),mean_queries=('queries','mean'),invalid_attempts=('invalid_attempts','sum'))
    a['yield_rate']=a.witnesses/a.n; a['oracle_rate']=a.oracle_count/a.n; a['conditional_yield']=a.witnesses/a.oracle_count.replace(0,np.nan); a['invalid_per_episode']=a.invalid_attempts/a.n
    return a
summary=aggregate(['split','method','mode','k']); summary.to_csv(OUT/'budget_summary.csv',index=False)
aggregate(['split','method','mode','k','family']).to_csv(OUT/'family_budget.csv',index=False)
# Seed-specific effects on locked unseen persistent k=2 (exploratory) and primary pooled endpoint.
block=res[(res.split=='unseen')&(res['mode']==1)&(res.k==2)]
base=block[block.method=='fixed_full16'].set_index('episode_id').sort_index()
assert len(base)>0
rng=np.random.default_rng(SEED+128)
def interval(delta,fam):
    z=pd.DataFrame({'family':np.asarray(fam),'delta':np.asarray(delta)}).groupby('family').delta.agg(['sum','count'])
    idx=rng.integers(0,len(z),(CFG['bootstrap_reps'],len(z)))
    boot=z['sum'].to_numpy()[idx].sum(1)/z['count'].to_numpy()[idx].sum(1)
    lo,hi=np.quantile(boot,[.025,.975]); return float(np.mean(delta)),float(lo),float(hi),len(z)
def aligned(method):
    aa=block[block.method==method].set_index('episode_id').sort_index(); assert aa.index.equals(base.index) and np.array_equal(aa.family,base.family); return aa
primary_names=[f'robust_tcn__s{ts}_full16' for ts in TRAIN_SEEDS]
records=[]; seed_deltas=[]
for method in sorted(set(block.method)-{'fixed_full16'}):
    aa=aligned(method); delta=aa.witness.astype(float)-base.witness.astype(float); d,lo,hi,nf=interval(delta,base.family)
    records.append(dict(method=method,baseline='fixed_full16',delta=d,lo=lo,hi=hi,n=len(base),n_families=nf,primary=False))
    if method in primary_names: seed_deltas.append(delta.to_numpy())
assert len(seed_deltas)==len(TRAIN_SEEDS)
mean_delta=np.mean(seed_deltas,axis=0); d,lo,hi,nf=interval(mean_delta,base.family)
records.append(dict(method='robust_tcn_seed_mean',baseline='fixed_full16',delta=d,lo=lo,hi=hi,n=len(base),n_families=nf,primary=True))
intervals=pd.DataFrame(records); intervals.to_csv(OUT/'paired_family_bootstrap.csv',index=False)
seed_summary=summary[summary.method.str.contains('__s')].copy(); seed_summary['architecture']=seed_summary.method.str.split('__').str[0]
seed_summary.groupby(['split','architecture','mode','k'],as_index=False).agg(n_seeds=('yield_rate','size'),mean_yield=('yield_rate','mean'),sd_yield=('yield_rate','std'),min_yield=('yield_rate','min'),max_yield=('yield_rate','max'),mean_invalid_per_episode=('invalid_per_episode','mean')).to_csv(OUT/'seed_summary.csv',index=False)
print('PRIMARY:',intervals[intervals.primary].to_string(index=False))
fig,axs=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
for mode,ax in enumerate(axs):
    sub=summary[(summary.split=='unseen')&(summary['mode']==mode)]
    sub=sub.copy(); sub['group']=sub.method.str.replace(r'__s[0-9]+','',regex=True); curve=sub.groupby(['group','k'],as_index=False).yield_rate.mean()
    for name,g in curve.groupby('group'): ax.plot(g.k,g.yield_rate,marker='o',label=name)
    ax.set(title=['Cleared fault','Persistent fault'][mode],xlabel='Query budget',ylabel='Witness yield',xticks=BUDGETS); ax.grid(alpha=.2)
axs[1].legend(fontsize=7,loc='best'); fig.tight_layout(); fig.savefig(OUT/'unseen_budget_curves.png',dpi=180); plt.close(fig)
assert len(receipts)==sum(map(len,FAMILIES.values()))
assert all(len(pd.read_csv(OUT/f'{m}_training.csv'))==EPOCHS for m in MODELS)
assert (summary.yield_rate<=summary.oracle_rate+1e-12).all()
for _,g in summary.groupby(['split','method','mode']): assert (np.diff(g.sort_values('k').yield_rate)>=-1e-12).all()
# Recompute primary contrast directly from matched rows.
p=intervals.loc[intervals.primary].iloc[0]
check=summary[(summary.split=='unseen')&(summary['mode']==1)&(summary.k==2)].set_index('method').yield_rate
assert np.isclose(p.delta,np.mean([check[name] for name in primary_names])-check['fixed_full16'])
atom_json(OUT/'run.json',dict(run_id=RUN,profile=PROFILE,device=str(DEVICE),gpu=torch.cuda.get_device_name() if DEVICE.type=='cuda' else None,torch=torch.__version__,python=platform.python_version(),platform=platform.platform(),protocol_sha=digest(CFG),eligible={s:len(d['id']) for s,d in DATA.items()},planned=sum(r['planned'] for r in receipts),rows=len(res),checks='PASS',completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),limitations=['synthetic simulator only','family-cluster bootstrap descriptive','secondary comparisons unadjusted','smoke not paper evidence' if SMOKE else 'three training seeds; interval conditional on those seeds']))
for m in MODELS: shutil.copy2(CACHE/f'{m}.pt',OUT/f'{m}_weights.pt')
files=sorted(p for p in OUT.iterdir() if p.is_file() and p.name!='sha256.json' and not p.name.endswith('.sha256'))
atom_json(OUT/'sha256.json',{p.name:sha(p) for p in files})
archive=ROOT.parent/f'RECOVER_MTS_GPU4_{RUN}_evidence.zip'
tmp=archive.with_suffix('.tmp.zip')
with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for p in files+[OUT/'sha256.json']: z.write(p,p.name)
with zipfile.ZipFile(tmp) as z:
    assert z.testzip() is None
    for name,h in json.loads(z.read('sha256.json')).items(): assert hashlib.sha256(z.read(name)).hexdigest()==h
os.replace(tmp,archive)
print('VERIFIED',archive,'size MB',round(archive.stat().st_size/1e6,2),'SHA256',sha(archive))
if SMOKE: print('SMOKE ONLY — do not use in manuscript.')
else: print('PAPER RUN COMPLETE — upload the evidence ZIP for independent audit.')
try:
    from IPython.display import FileLink,display
    display(FileLink(os.path.relpath(archive)))
except ImportError: pass