from tep_studio import TennesseeEastmanProcess,RickerMultiLoopController
from dataclasses import dataclass

# Reference time step for full experiment; smoke is deliberately coarse and separate.
PROFILE=os.environ.get('RECOVER_PROFILE','paper') # paper or smoke
assert PROFILE in ('paper','smoke')
BASE=Path(os.environ.get('RECOVER_ROOT','/content/RECOVER_MTS_V4' if Path('/content').exists() else str(Path.cwd()/'RECOVER_MTS_V4')))
DT=.0005 if PROFILE=='paper' else .005
BLOCK=.05;WARM=.5;HORIZON=1.;DEADLINE=.75
DURS=(.25,.75,1.5) if PROFILE=='paper' else (.25,.75)
DEV_FAULTS=(1,2,4,5,6) if PROFILE=='paper' else (1,4,6)
NEW_FAULTS=(3,7,8,9) if PROFILE=='paper' else (2,)
NOM_SEEDS=list(range(31001,31009)) if PROFILE=='paper' else [31001,31002]
DEV_SEEDS=list(range(32001,32007)) if PROFILE=='paper' else [32001,32002]
CAL_SEEDS=list(range(33001,33013)) if PROFILE=='paper' else [33001]
TEST_SEEDS=list(range(34001,34009)) if PROFILE=='paper' else [34001,34002]
POLICIES={'feedback':(), 'reset_now':(0.,), 'reset_025':(.25,), 'reset_050':(.5,), 'reset_twice':(0.,.5), 'hold':()}
CANDIDATES=[k for k in POLICIES if k!='hold'] # negative control excluded from portfolio
SIGNALS=('reactor_pressure','reactor_temperature','reactor_level','separator_level','stripper_level','separator_temperature')
ENV=environment(['tep-studio','numpy','pandas','scipy','scikit-learn','matplotlib'])
assert ENV['tep-studio']=='0.1.1'
CFG=dict(schema='RECOVER-MTS-V4-N1-v1',code_sha256=CODE_SHA,profile=PROFILE,dt=DT,block=BLOCK,warm=WARM,horizon=HORIZON,deadline=DEADLINE,durations=DURS,dev_faults=DEV_FAULTS,new_faults=NEW_FAULTS,nom_seeds=NOM_SEEDS,dev_seeds=DEV_SEEDS,cal_seeds=CAL_SEEDS,test_seeds=TEST_SEEDS,policies=POLICIES,candidates=CANDIDATES,signals=SIGNALS,environment=ENV)
RUN_ID=hashlib.sha256(canonical(CFG)).hexdigest()[:16];ROOT=BASE/PROFILE/('n1_'+RUN_ID);ROOT.mkdir(parents=True,exist_ok=True)
atomic_json(ROOT/'protocol.json',CFG)
print('Run',RUN_ID,'profile',PROFILE,'output',ROOT)
assert not set(DEV_FAULTS)&set(NEW_FAULTS)
assert len(set(NOM_SEEDS+DEV_SEEDS+CAL_SEEDS+TEST_SEEDS))==len(NOM_SEEDS+DEV_SEEDS+CAL_SEEDS+TEST_SEEDS)
def steps(t):return round(t/DT)
def blocks(m): 
    k=steps(BLOCK);return m[:len(m)//k*k].reshape(-1,k,m.shape[1]).mean(axis=1)
@dataclass
class Anchor:
    snapshot: object
    controller: object
    measurements: np.ndarray
    action: np.ndarray
    time: float
class Branch:
    def __init__(self,seed):
        self.sim=TennesseeEastmanProcess();self.m,info=self.sim.reset(seed=float(seed))
        self.u=info['implemented_action'].copy();self.ctrl=RickerMultiLoopController();self.ctrl.reset(self.m,time=self.sim.time)
    def snapshot(self):return Anchor(self.sim.snapshot(),deepcopy(self.ctrl),self.m.copy(),self.u.copy(),self.sim.time)
    def restore(self,a):
        self.sim.restore(a.snapshot);self.ctrl=deepcopy(a.controller);self.m=a.measurements.copy();self.u=a.action.copy()
        assert abs(self.sim.time-a.time)<1e-9
    def run(self,n,fault=0,policy='feedback'):
        d=np.zeros(28)
        if fault:d[fault-1]=1.
        m=[];u=[];margin=[];shutdown=[];times=[];finite=[]
        resets={steps(x) for x in POLICIES[policy]}
        for k in range(n):
            if k in resets:self.ctrl.reset(self.m,time=self.sim.time)
            a=self.u.copy() if policy=='hold' else self.ctrl.compute_action(self.m,time=self.sim.time)[0]
            r=self.sim.advance(a,control_interval=DT,disturbances=d)
            self.m=r.measurements.copy();self.u=r.implemented_action.copy()
            mm=np.asarray(list(r.constraint_margins.values()),float)
            ok=bool(mm.size and np.isfinite(mm).all() and np.isfinite(self.m).all() and np.isfinite(self.u).all())
            m.append(self.m.copy());u.append(self.u.copy());margin.append(float(mm.min()) if ok else np.nan)
            shutdown.append(bool(r.shutdown_status['terminated']));times.append(float(self.sim.time));finite.append(ok)
            if shutdown[-1] or not ok:break
        return dict(m=np.asarray(m),u=np.asarray(u),margin=np.asarray(margin),shutdown=np.asarray(shutdown),time=np.asarray(times),finite=np.asarray(finite))
def valid(r,n):
    return bool(len(r['m'])==n and r['finite'].all() and not r['shutdown'].any() and (r['margin']>=0).all() and ((r['u']>=-1e-9)&(r['u']<=100+1e-9)).all())
def feat(m,u):
    n=steps(.25);m=m[-n:];u=u[-n:]
    return np.r_[m[-1],m.mean(0),m.std(0),m[-1]-m[0],u[-1],u.mean(0)]
# Deterministic anchor replay including controller memory
p=Branch(987654);p.run(10,1);a=p.snapshot();r=p.run(10,1);p.restore(a);z=p.run(10,1)
assert all(np.array_equal(r[k],z[k]) for k in r)
p.restore(a);p.run(10,1,'reset_now');p.restore(a);z=p.run(10,1)
assert all(np.array_equal(r[k],z[k]) for k in r)
print('Replay preflight PASS')
names=[v.name for v in p.sim.schema.measurements];IDX=[names.index(x) for x in SIGNALS]
def nominal(seed):
    q=Branch(seed);r=q.run(steps(3.))
    if not valid(r,steps(3.)):raise RuntimeError('nominal invalid '+str(seed))
    return blocks(r['m'][steps(WARM):,IDX])
def calibrate():
    z=np.vstack([nominal(s) for s in NOM_SEEDS]);center=np.median(z,axis=0);scale=np.maximum(1.4826*np.median(abs(z-center),axis=0),1e-6)
    threshold=float(np.quantile(np.max(abs((z-center)/scale),axis=1),.995))
    return center,scale,threshold
CENTER,SCALE,TH=calibrate()
def score(m):
    b=blocks(m[:,IDX]);return np.max(abs((b-CENTER)/SCALE),axis=1)
atomic_json(ROOT/'band.json',dict(center=CENTER.tolist(),scale=SCALE.tolist(),threshold=TH,indices=IDX,measurement_names=names))
rows=[]
for seed in TEST_SEEDS:
    z=nominal(seed);s=np.max(abs((z-CENTER)/SCALE),axis=1)
    rows.append(dict(seed=seed,blocks=len(s),inside=int((s<=TH).sum())))
atomic_csv(ROOT/'nominal_test.csv',pd.DataFrame(rows))
print('Nominal block coverage',sum(x['inside'] for x in rows),sum(x['blocks'] for x in rows))
# Each atomic shard comprises one anchor, raw prehistory/branch traces, rows, and receipt.
def scenarios():
    for phase,seeds,fs in [('development',DEV_SEEDS,DEV_FAULTS),('calibration',CAL_SEEDS,DEV_FAULTS),('test_seen',TEST_SEEDS,DEV_FAULTS),('test_unseen',TEST_SEEDS,NEW_FAULTS)]:
        for seed,fault,dur in itertools.product(seeds,fs,DURS):yield phase,seed,fault,dur
def anchor_id(seed,fault,dur):return f'{seed}_{fault}_{dur:.2f}'
def pack_r(arr,prefix,r):
    for k,v in r.items():arr[prefix+'__'+k]=v
def run_anchor(phase,seed,fault,dur):
    aid=anchor_id(seed,fault,dur);d=ROOT/'shards';j=d/(aid+'.json');n=d/(aid+'.npz')
    # Never trust a receipt without verifying run ID and raw hash.
    if j.exists() and n.exists():
        old=json.loads(j.read_text())
        if old.get('run_id')==RUN_ID and old.get('npz_sha256')==sha(n):return old
        raise RuntimeError('corrupt or incompatible checkpoint '+aid)
    p=Branch(seed);warm=p.run(steps(WARM));pre=p.run(steps(dur),fault)
    arow=dict(anchor=aid,phase=phase,seed=seed,fault=fault,duration=dur,eligible=False)
    rr=[];arr={};pack_r(arr,'warm',warm);pack_r(arr,'pre',pre)
    if valid(warm,steps(WARM)) and valid(pre,steps(dur)):
        s=score(pre['m']);outside=bool(s[-1]>TH)
        arow.update(eligible=True,outside=outside,anchor_score=float(s[-1]),**{f'x{i:03d}':float(v) for i,v in enumerate(feat(pre['m'],pre['u']))})
        a=p.snapshot()
        for mode in ('cleared','persistent'):
            for pol in POLICIES:
                p.restore(a);t=time.perf_counter();r=p.run(steps(HORIZON),0 if mode=='cleared' else fault,pol);elapsed=time.perf_counter()-t
                pack_r(arr,mode+'__'+pol,r)
                ss=score(r['m']);pathok=valid(r,steps(HORIZON));dwell=bool(len(ss)==round(HORIZON/BLOCK) and np.all(ss[round(DEADLINE/BLOCK):]<=TH))
                rr.append(dict(anchor=aid,phase=phase,seed=seed,fault=fault,duration=dur,mode=mode,policy=pol,outside=outside,path_ok=pathok,dwell=dwell,witness=bool(outside and pathok and dwell),shutdown=bool(r['shutdown'].any()),steps=len(r['m']),elapsed_s=float(elapsed)))
    else:arow['exclusion']='pre_anchor_invalid'
    atomic_npz(n,**arr)
    receipt=dict(run_id=RUN_ID,anchor=arow,branches=rr,npz_sha256=sha(n))
    atomic_json(j,receipt);return receipt
