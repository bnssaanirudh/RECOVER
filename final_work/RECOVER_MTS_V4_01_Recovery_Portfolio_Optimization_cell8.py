# Fixed policy selection from development only. One executed policy per test
# anchor in conceptual evaluation; full library used offline only for counterfactual comparison.
X=A.loc[A.eligible & A.outside.eq(True)].copy()
F=[c for c in X if c.startswith('x') and c[1:].isdigit()]
assert len(F)==188
results=[];pred=[];summ=[];budgets=[]
for mode in ('cleared','persistent'):
    Y=R.loc[(R['mode']==mode)&R.outside&R.policy.isin(CANDIDATES)].pivot(index='anchor',columns='policy',values='witness').astype(int)
    T=X.merge(Y,on='anchor',how='inner',validate='one_to_one')
    tr=T[T.phase=='development'];assert len(tr)>0,'no dev anchors outside band'
    order=sorted(CANDIDATES,key=lambda p:(-tr[p].mean(),CANDIDATES.index(p)))
    # Separate policy response models, fixed hyperparameters: no evaluation labels consulted.
    models={}
    for pol in CANDIDATES:
        y=tr[pol]
        if y.nunique()<2:models[pol]=float(y.mean())
        else:
            model=RandomForestClassifier(n_estimators=200,max_depth=5,min_samples_leaf=4,random_state=42,n_jobs=1)
            model.fit(tr[F],y);models[pol]=model
    for phase in ('calibration','test_seen','test_unseen'):
        te=T[T.phase==phase].copy()
        if te.empty:continue
        prob=np.column_stack([np.full(len(te),models[k]) if isinstance(models[k],float) else models[k].predict_proba(te[F])[:,1] for k in CANDIDATES])
        top=np.argsort(-prob,axis=1,kind='stable')
        for i,(_,row) in enumerate(te.iterrows()):
            policies=[CANDIDATES[j] for j in top[i]]
            base=dict(anchor=row.anchor,phase=phase,mode=mode,seed=int(row.seed),fault=int(row.fault),duration=float(row.duration))
            _rr=R.loc[(R.anchor==row.anchor)&(R['mode']==mode)].set_index('policy')
            for method,k in [('feedback','feedback'),('reset_now','reset_now'),('train_best',order[0]),('learned_top1',policies[0]),('hold','hold')]:
                results.append(dict(**base,method=method,chosen=k,witness=bool(_rr.loc[k,'witness']),path_ok=bool(_rr.loc[k,'path_ok']),budget=1))
            for k in (1,2,3,len(CANDIDATES)):
                # "budget k" is an offline simulator-search oracle among top-k; not a deployed policy.
                budgets.append(dict(**base,k=k,learned_topk=bool(row[policies[:k]].any()),fixed_topk=bool(row[order[:k]].any())))
            pred.append(dict(**base,**{f'p_{p}':float(prob[i,j]) for j,p in enumerate(CANDIDATES)}))
O=pd.DataFrame(results);B=pd.DataFrame(budgets);P=pd.DataFrame(pred)
atomic_csv(ROOT/'policy_eval.csv',O);atomic_csv(ROOT/'budget_eval.csv',B);atomic_csv(ROOT/'policy_predictions.csv',P)
for (phase,mode,method),q in O.groupby(['phase','mode','method']):
    est,lo,hi=rate_ci_seed(q,'witness')
    summ.append(dict(phase=phase,mode=mode,method=method,n=len(q),seed_clusters=q.seed.nunique(),rate=est,lo=lo,hi=hi,valid_rate=q.path_ok.mean()))
S=pd.DataFrame(summ);atomic_csv(ROOT/'policy_summary.csv',S)
# Paired delta learned selector vs fixed train-best; intervals conditional on sampled fault families.
D=O.pivot(index=['phase','mode','anchor','seed','fault'],columns='method',values='witness').reset_index()
D['delta']=D['learned_top1'].astype(int)-D['train_best'].astype(int)
delta=[]
for (phase,mode),q in D.groupby(['phase','mode']):
    est,lo,hi=rate_ci_seed(q,'delta');delta.append(dict(phase=phase,mode=mode,n=len(q),seed_clusters=q.seed.nunique(),delta=est,lo=lo,hi=hi))
atomic_csv(ROOT/'paired_deltas.csv',pd.DataFrame(delta))
atomic_csv(ROOT/'budget_summary.csv',B.groupby(['phase','mode','k']).agg(learned_rate=('learned_topk','mean'),fixed_rate=('fixed_topk','mean'),n=('learned_topk','size')).reset_index())
print(S.to_string(index=False));print(pd.DataFrame(delta).to_string(index=False))
# Plot independent test results without hiding negative outcomes.
fig,axs=plt.subplots(1,2,figsize=(12,4),sharey=True,layout='constrained')
for ax,phase in zip(axs,['test_seen','test_unseen']):
    q=S[S.phase==phase]
    if q.empty:ax.text(.5,.5,'No eligible outside anchors',ha='center');continue
    q.pivot(index='method',columns='mode',values='rate').plot.bar(ax=ax,ylim=(0,1),color=['#1f778c','#bd742a'])
    ax.set_title(phase);ax.set_ylabel('Witness fraction');ax.set_xlabel('');ax.tick_params(axis='x',rotation=30)
fig.savefig(ROOT/'policy_comparison.png',dpi=200);plt.show();plt.close(fig)
# Full per-anchor raw NPZ stays on selected disk; archive is small and includes receipts/checksums.
atomic_json(ROOT/'completion.json',dict(run_id=RUN_ID,profile=PROFILE,complete=True,expected_anchors=len(expected),actual_anchors=len(A),eligible=int(A.eligible.sum()),branches=len(R),outside=int(A.outside.eq(True).sum()),raw_verified=True,raw_shards=len(receipts),raw_bytes=sum((ROOT/'shards'/(q['anchor']['anchor']+'.npz')).stat().st_size for q in receipts),selection='development only; test labels not used to fit'))
manifest_files=['protocol.json','band.json','nominal_test.csv','anchors.csv','branches.csv','eligibility_flow.csv','shard_manifest.json','policy_eval.csv','budget_eval.csv','policy_predictions.csv','policy_summary.csv','paired_deltas.csv','budget_summary.csv','policy_comparison.png','completion.json']
out=zip_evidence(ROOT,manifest_files,BASE/PROFILE/f'RECOVER_MTS_N1_{RUN_ID}_evidence.zip')
print('Evidence archive:',out,'; retain raw shards at',ROOT/'shards')
