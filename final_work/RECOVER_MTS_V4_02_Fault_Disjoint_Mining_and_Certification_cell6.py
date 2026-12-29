# Pre-specified primary classifier, no post-hoc selection.
PRIMARY='history_logistic';ALPHA=.10
Q=P[P.method==PRIMARY].copy()
def higher_group_quantile(values,alpha):
    values=np.sort(np.asarray(values,float));n=len(values);rank=math.ceil((n+1)*(1-alpha))
    return 1.0 if rank>n else float(values[rank-1])
def cp_upper(k,n,alpha=.05):
    return None if n==0 else (1. if k==n else float(beta.ppf(1-alpha,k+1,n-k)))
# Empty eligible groups contribute zero (simultaneous coverage is vacuous on empty group).
# Test coverage guarantee only under exchangeability of whole seed clusters for same fixed fault grid.
conf=[];cuts=[];groups=[]
for mode in ('cleared','persistent'):
    c=Q[(Q['mode']==mode)&(Q.phase=='calibration')].copy()
    c['nonconf']=np.where(c.y==1,1-c.p,c.p)
    scores=c.groupby('seed').nonconf.max().reindex(cfg['cal_seeds'],fill_value=0).to_numpy()
    q=higher_group_quantile(scores,ALPHA);cuts.append(dict(mode=mode,alpha=ALPHA,calibration_groups=len(scores),q=q,group_max_scores=scores.tolist(),primary=PRIMARY))
    for phase in ('test_seen','test_unseen'):
        t=Q[(Q['mode']==mode)&(Q.phase==phase)].copy()
        t['include0']=t.p<=q;t['include1']=(1-t.p)<=q
        t['covered']=np.where(t.y==1,t.include1,t.include0)
        t['singleton']=t.include0^t.include1
        t['assert_witness']=t.include1&~t.include0
        t['false_witness']=t.assert_witness&(t.y==0)
        for row in t.to_dict('records'):conf.append(row)
        for seed in cfg['test_seeds']:
            g=t[t.seed==seed]
            groups.append(dict(mode=mode,phase=phase,seed=seed,n=len(g),all_covered=bool(g.covered.all()),any_false_witness=bool(g.false_witness.any()),asserted=int(g.assert_witness.sum())))
C=pd.DataFrame(conf);G=pd.DataFrame(groups)
atomic_json(ROOT/'calibration_thresholds.json',cuts);atomic_csv(ROOT/'prediction_sets.csv',C);atomic_csv(ROOT/'seed_group_coverage.csv',G)
summary=[]
for (phase,mode),g in G.groupby(['phase','mode']):
    t=C[(C.phase==phase)&(C['mode']==mode)]
    informative=g[g.n>0];n=len(g);k=int(g.any_false_witness.sum())
    summary.append(dict(phase=phase,mode=mode,seed_groups=n,nonempty_groups=len(informative),all_group_coverage=float(g.all_covered.mean()),nonempty_group_coverage=float(informative.all_covered.mean()) if len(informative) else None,n=len(t),row_coverage=float(t.covered.mean()) if len(t) else None,singleton_rate=float(t.singleton.mean()) if len(t) else None,asserted_witnesses=int(t.assert_witness.sum()),false_witnesses=int(t.false_witness.sum()),false_assertion_seed_upper_95=cp_upper(k,n),interpretation='conditional on exchangeable seed clusters, same fixed fault grid' if phase=='test_seen' else 'descriptive under fault shift; no conformal guarantee'))
CS=pd.DataFrame(summary);atomic_csv(ROOT/'uncertainty_summary.csv',CS);print(CS.to_string(index=False))
assert higher_group_quantile([.1,.2,.3,.4],.1)==1.0
assert higher_group_quantile(np.arange(12)/12,.1)==11/12
# Reliability bins and atlas. No inference on cells with suppressed/absent denominator.
q=Q[Q.phase.str.startswith('test')].copy();q['bin']=pd.cut(q.p,[-.001,.2,.4,.6,.8,1.001],include_lowest=True).astype(str)
rel=q.groupby(['phase','mode','bin']).agg(n=('y','size'),observed=('y','mean'),predicted=('p','mean')).reset_index()
atomic_csv(ROOT/'reliability_bins.csv',rel)
atlas=T.groupby(['phase','mode','fault','duration']).y.agg(n='size',witnessed='sum').reset_index();atlas['unresolved']=atlas.n-atlas.witnessed
atomic_csv(ROOT/'witness_atlas.csv',atlas)
fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
z=S[S.phase=='test_unseen']
if not z.empty:z.pivot(index='method',columns='mode',values='brier').plot.bar(ax=ax,color=['#1f778c','#bd742a'])
else:ax.text(.5,.5,'No eligible unseen-fault anchors',ha='center')
ax.set_ylabel('Brier score (lower is better)');ax.set_xlabel('');ax.tick_params(axis='x',rotation=25);ax.set_title('Unseen fault + unseen seed evaluation')
fig.savefig(ROOT/'unseen_fault_brier.png',dpi=200);plt.show();plt.close(fig)
