expected=list(scenarios());print('Expected anchors:',len(expected),'max branches',len(expected)*2*len(POLICIES))
receipts=[];t=time.perf_counter()
for i,(phase,seed,fault,dur) in enumerate(expected):
    receipts.append(run_anchor(phase,seed,fault,dur))
    if (i+1)%10==0 or i+1==len(expected):print(f'{i+1}/{len(expected)} anchors, elapsed {(time.perf_counter()-t)/60:.1f} min',flush=True)
A=pd.DataFrame([x['anchor'] for x in receipts]);R=pd.DataFrame([y for x in receipts for y in x['branches']])
assert A.anchor.is_unique and len(A)==len(expected)
assert not R.duplicated(['anchor','mode','policy']).any()
assert len(R)==int(A.eligible.sum())*2*len(POLICIES)
assert (R.witness==(R.outside&R.path_ok&R.dwell)).all()
assert not (R.witness&R.shutdown).any()
# Reload full raw traces and independently recompute every branch classification.
for q in receipts:
    a=q['anchor'];raw=ROOT/'shards'/(a['anchor']+'.npz')
    assert sha(raw)==q['npz_sha256']
    with np.load(raw,allow_pickle=False) as z:
        def unpack(prefix):return {k:z[prefix+'__'+k] for k in ('m','u','margin','shutdown','time','finite')}
        pre=unpack('pre');warm=unpack('warm')
        assert a['eligible']==(valid(pre,steps(a['duration'])) and valid(warm,steps(WARM)))
        if not a['eligible']:continue
        # Recompute features and out-of-band status from original observations.
        assert np.allclose(feat(pre['m'],pre['u']),[a[f'x{i:03d}'] for i in range(188)])
        outside=bool(score(pre['m'])[-1]>TH);assert outside==a['outside']
        for row in q['branches']:
            r=unpack(row['mode']+'__'+row['policy']);ss=score(r['m'])
            dwell=bool(len(ss)==round(HORIZON/BLOCK) and np.all(ss[round(DEADLINE/BLOCK):]<=TH))
            assert row['path_ok']==valid(r,steps(HORIZON)) and row['dwell']==dwell
            assert row['witness']==(outside and row['path_ok'] and dwell)
atomic_csv(ROOT/'anchors.csv',A);atomic_csv(ROOT/'branches.csv',R)
flow=A.assign(is_outside=A.outside.eq(True)).groupby(['phase','fault']).agg(planned=('anchor','size'),eligible=('eligible','sum'),outside=('is_outside','sum')).reset_index()
flow['pre_anchor_invalid']=flow.planned-flow.eligible
flow['already_in_band']=flow.eligible-flow.outside
atomic_csv(ROOT/'eligibility_flow.csv',flow);print(flow.to_string(index=False))
atomic_json(ROOT/'shard_manifest.json',{q['anchor']['anchor']:q['npz_sha256'] for q in receipts})
print('Raw trace replay/label audit PASS',len(receipts),'shards')
