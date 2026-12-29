"""Verify evidence tables, denominator consistency, cross-mode panels."""
from pathlib import Path
import pandas as pd,numpy as np,json
p=Path('evidence/tep_v3')
reports={}
for tag in ('main','fine','fine_positive'):
    if not (p/f'{tag}_rollouts.csv').exists():continue
    a=pd.read_csv(p/f'{tag}_anchors.csv');r=pd.read_csv(p/f'{tag}_rollouts.csv');n=pd.read_csv(p/f'{tag}_nominal.csv')
    assert a.anchor.is_unique
    assert not r.duplicated(['anchor','persistent','policy']).any()
    assert len(r)==6*a.eligible.sum()
    assert (r.witness==(r.valid_path&r.target_dwell&r.anchor_outside)).all()
    assert not (r.witness & r.shutdown).any()
    assert (r.groupby('anchor').anchor_outside.nunique()==1).all()
    assert r.groupby('anchor').size().eq(6).all()
    reports[tag]={'anchors':int(len(a)),'branches':int(len(r)),'outside':int(a.anchor_outside.sum()),'nominal_blocks_inside':int(n.inside.sum()),'nominal_blocks':int(n.blocks.sum()),'any_witness':{str(k):int(v) for k,v in r[r.anchor_outside].groupby(['persistent','anchor']).witness.max().groupby('persistent').sum().items()}}
    if tag!='main':
        base=pd.read_csv(p/'main_rollouts.csv')
        m=base.merge(r,on=['anchor','persistent','policy'],suffixes=('_coarse','_fine'),validate='one_to_one')
        assert len(m)==len(r)
        reports[tag]['paired_coarse_vs_fine']={'branches':int(len(m)),'anchor_status_disagreements':int(m.loc[m.anchor_outside_coarse!=m.anchor_outside_fine,'anchor'].nunique()),'witness_disagreements':int((m.witness_coarse!=m.witness_fine).sum()),'path_disagreements':int((m.valid_path_coarse!=m.valid_path_fine).sum()),'coarse_witnesses':int(m.witness_coarse.sum()),'fine_witnesses':int(m.witness_fine.sum())}
        m[['anchor','persistent','policy','anchor_outside_coarse','anchor_outside_fine','witness_coarse','witness_fine','valid_path_coarse','valid_path_fine']].to_csv(p/f'{tag}_resolution_comparison.csv',index=False)
pred=pd.read_csv(p/'mining_oof_predictions.csv')
assert not pred.duplicated(['persistent','split','method','anchor']).any()
assert pred.prob.between(0,1).all()
assert pred.groupby(['persistent','split','method']).size().eq(reports['main']['outside']).all()
(p/'verification.json').write_text(json.dumps(reports,indent=2))
print(json.dumps(reports,indent=2))
