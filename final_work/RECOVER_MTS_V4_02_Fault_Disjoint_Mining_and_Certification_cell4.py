from io import BytesIO
PROFILE=os.environ.get('RECOVER_PROFILE','paper');assert PROFILE in ('paper','smoke')
BASE=Path(os.environ.get('RECOVER_ROOT','/content/RECOVER_MTS_V4' if Path('/content').exists() else str(Path.cwd()/'RECOVER_MTS_V4')))
# In a separate session set RECOVER_N1_ZIP explicitly or upload the N1 evidence zip into BASE/PROFILE.
input_override=os.environ.get('RECOVER_N1_ZIP','')
if input_override:INPUT=Path(input_override)
else:
    choices=list((BASE/PROFILE).glob('RECOVER_MTS_N1_*_evidence.zip'))
    if len(choices)!=1:raise RuntimeError('Set RECOVER_N1_ZIP to the exact completed Notebook 1 evidence ZIP (found '+str(len(choices))+')')
    INPUT=choices[0]
blobs=load_evidence(INPUT)
cfg=json.loads(blobs['protocol.json']);completion=json.loads(blobs['completion.json'])
assert cfg['schema']=='RECOVER-MTS-V4-N1-v1' and completion['complete'] and completion['raw_verified']
assert cfg['profile']==PROFILE==completion['profile']
assert hashlib.sha256(canonical(cfg)).hexdigest()[:16]==completion['run_id']
assert not set(cfg['dev_faults'])&set(cfg['new_faults'])
all_seeds=cfg['nom_seeds']+cfg['dev_seeds']+cfg['cal_seeds']+cfg['test_seeds'];assert len(set(all_seeds))==len(all_seeds)
A=pd.read_csv(BytesIO(blobs['anchors.csv']));R=pd.read_csv(BytesIO(blobs['branches.csv']))
assert len(A)==completion['actual_anchors']==completion['expected_anchors'] and A.anchor.is_unique
assert len(R)==completion['branches'] and not R.duplicated(['anchor','mode','policy']).any()
assert len(R)==int(A.eligible.sum())*2*len(cfg['policies'])
assert (R.witness==(R.outside&R.path_ok&R.dwell)).all()
expected={(phase,s,f,float(d)) for phase,seeds,faults in [('development',cfg['dev_seeds'],cfg['dev_faults']),('calibration',cfg['cal_seeds'],cfg['dev_faults']),('test_seen',cfg['test_seeds'],cfg['dev_faults']),('test_unseen',cfg['test_seeds'],cfg['new_faults'])] for s,f,d in itertools.product(seeds,faults,cfg['durations'])}
assert set(A[['phase','seed','fault','duration']].itertuples(index=False,name=None))==expected
assert R.merge(A[['anchor','phase','seed','fault','duration']],on=['anchor','phase','seed','fault','duration'],how='inner').shape[0]==len(R)
assert set(R.policy)==set(cfg['policies']) and set(R['mode'])=={'cleared','persistent'}
assert R.groupby('anchor').size().eq(2*len(cfg['policies'])).all()
RUN_ID=hashlib.sha256(canonical(dict(code_sha256=CODE_SHA,source_sha=sha(INPUT),profile=PROFILE))).hexdigest()[:16]
ROOT=BASE/PROFILE/('n2_'+RUN_ID);ROOT.mkdir(parents=True,exist_ok=True)
atomic_json(ROOT/'source.json',dict(source_file=INPUT.name,source_sha256=sha(INPUT),source_run_id=completion['run_id'],profile=PROFILE,code_sha256=CODE_SHA,environment=environment(['numpy','pandas','scipy','scikit-learn','matplotlib'])))
print('Verified input:',INPUT,'anchors',len(A),'branches',len(R))
F=[c for c in A if c.startswith('x') and c[1:].isdigit()];assert len(F)==188
X=A.loc[A.eligible&A.outside.eq(True)].copy()
Y=R.loc[R.outside&R.policy.isin(cfg['candidates'])].groupby(['anchor','mode']).witness.max().rename('y').reset_index()
T=X.merge(Y,on='anchor',validate='one_to_many');T['y']=T.y.astype(int)
assert len(T)==2*len(X)
# Inputs are pre-anchor history only. Fault and duration appear only in metadata baseline.
def fitted_predict(tr,te,method):
    y=tr.y.to_numpy();prior=float(y.mean())
    if method=='prior' or len(np.unique(y))<2:return np.full(len(te),prior)
    if method=='condition_lookup':
        out=[]
        for row in te.itertuples():
            same=(tr.fault==row.fault)&(tr.duration==row.duration)
            out.append((tr.loc[same,'y'].sum()+2*prior)/(same.sum()+2))
        return np.asarray(out)
    f=['anchor_score'] if method=='anchor_score' else F
    if method=='history_rf':model=RandomForestClassifier(n_estimators=200,max_depth=5,min_samples_leaf=4,random_state=42,n_jobs=1)
    else:model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=3000))
    model.fit(tr[f],y);return model.predict_proba(te[f])[:,1]
METHODS=('prior','condition_lookup','anchor_score','history_logistic','history_rf')
P=[]
for mode in ('cleared','persistent'):
    tr=T[(T['mode']==mode)&(T.phase=='development')]
    assert len(tr)>0
    for phase in ('calibration','test_seen','test_unseen'):
        te=T[(T['mode']==mode)&(T.phase==phase)]
        if te.empty:continue
        for method in METHODS:
            pp=fitted_predict(tr,te,method)
            for row,p in zip(te.itertuples(),pp):P.append(dict(anchor=row.anchor,seed=row.seed,fault=row.fault,duration=row.duration,phase=phase,mode=mode,y=row.y,method=method,p=float(p)))
P=pd.DataFrame(P);assert P.p.between(0,1).all()
atomic_csv(ROOT/'predictions.csv',P)
S=[]
for (phase,mode,method),q in P.groupby(['phase','mode','method']):
    y=q.y.to_numpy();p=q.p.to_numpy();u=len(np.unique(y))==2
    S.append(dict(phase=phase,mode=mode,method=method,n=len(y),positives=int(y.sum()),seed_clusters=q.seed.nunique(),fault_families=q.fault.nunique(),auroc=roc_auc_score(y,p) if u else np.nan,ap=average_precision_score(y,p) if u else np.nan,brier=brier_score_loss(y,p)))
S=pd.DataFrame(S);atomic_csv(ROOT/'mining_metrics.csv',S);print(S.to_string(index=False))

# Seed-cluster bootstrap for primary model, conditional on these fixed fault grids.
# AUROC/AP absent where the sampled outcomes contain only one class.
intervals=[]
for (phase,mode),q in P[(P.method=='history_logistic')&P.phase.str.startswith('test')].groupby(['phase','mode']):
    seed_groups=[g for _,g in q.groupby('seed')];rng=np.random.default_rng(142)
    vals={'auroc':[],'ap':[],'brier':[]}
    for _ in range(1000):
        dd=pd.concat([seed_groups[j] for j in rng.integers(len(seed_groups),size=len(seed_groups))],ignore_index=True)
        y=dd.y.to_numpy();pp=dd.p.to_numpy()
        vals['brier'].append(brier_score_loss(y,pp))
        if len(np.unique(y))==2:
            vals['auroc'].append(roc_auc_score(y,pp));vals['ap'].append(average_precision_score(y,pp))
    for metric,v in vals.items():
        intervals.append(dict(phase=phase,mode=mode,metric=metric,valid_resamples=len(v),attempted_resamples=1000,lo=float(np.quantile(v,.025)) if v else np.nan,hi=float(np.quantile(v,.975)) if v else np.nan,seed_clusters=len(seed_groups),interpretation='descriptive, fixed fault grid; small group counts limit inference'))
atomic_csv(ROOT/'primary_cluster_intervals.csv',pd.DataFrame(intervals))
