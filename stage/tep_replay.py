"""Recompute TEP V3 labels from archived block scores; not a simulator rerun."""
import json, hashlib, itertools
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'inputs/v3/evidence/tep_v3'
OUT=ROOT/'results'
def main(src=SRC):
    src=Path(src)
    reports=[];sensitivity=[];allrows=[]
    for line in (src/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split(maxsplit=1);name=name.strip().lstrip('*')
        # original checksum paths may be relative to V3 root
        path=src/name
        if not path.is_file(): path=src.parent.parent/name
        if not path.is_file(): path=src/Path(name).name
        assert path.is_file(),name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,name
    for tag in ['main','fine','fine_positive']:
        conf=json.loads((src/f'{tag}_protocol.json').read_text()); r=pd.read_csv(src/f'{tag}_rollouts.csv'); a=pd.read_csv(src/f'{tag}_anchors.csv'); tr=pd.read_csv(src/f'{tag}_score_traces.csv.gz')
        keys=['anchor','persistent','policy']; assert not tr.duplicated(keys+['block']).any()
        g=tr.groupby(keys); n=round(conf['horizon']/conf['block']); deadline=round(conf['deadline']/conf['block']); th=conf['threshold']
        # each stored score trace must have contiguous blocks
        assert g.block.apply(lambda z: np.array_equal(np.sort(z),np.arange(1,len(z)+1))).all()
        z=g.score.agg(n='size',endpoint='last').reset_index()
        # use pivot to calculate the dwell fully independently from saved target_dwell flags
        p=tr.pivot(index=keys,columns='block',values='score').reindex(columns=range(1,n+1))
        target=p.notna().all(axis=1)&p.loc[:,deadline+1:].le(th).all(axis=1)
        t=target.rename('recomputed_target').reset_index()
        m=r.merge(t,on=keys,validate='one_to_one').merge(a[['anchor','anchor_score']],on='anchor',validate='many_to_one').merge(z,on=keys,validate='one_to_one')
        assert len(m)==len(r)
        m['recomputed_outside']=m.anchor_score>th
        m['recomputed_witness']=m.recomputed_target&m.recomputed_outside&m.valid_path
        assert np.allclose(m.endpoint,m.endpoint_score)
        assert (m.recomputed_target==m.target_dwell).all()
        assert (m.recomputed_outside==m.anchor_outside).all()
        assert (m.recomputed_witness==m.witness).all()
        assert (m.n==np.floor(m.steps*conf['dt']/conf['block']+1e-8)).all()
        m['panel']=tag;allrows.append(m)
        reports.append(dict(panel=tag,branches=len(m),anchors=len(a),outside=int(a.anchor_outside.sum()),witnesses=int(m.witness.sum()),target_disagreement=int((m.recomputed_target!=m.target_dwell).sum()),witness_disagreement=int((m.recomputed_witness!=m.witness).sum())))
        if tag=='main':
            base=m.set_index(keys)
            for factor,dwell in itertools.product([.75,1,1.25,1.5],[.15,.25,.4]):
                d=round(dwell/conf['block'])
                w=(p.notna().all(axis=1)&p.iloc[:,-d:].le(th*factor).all(axis=1)&base.valid_path.reindex(p.index))
                eligible=base.anchor_score.reindex(p.index)>th*factor
                t=pd.DataFrame({'witness':w&eligible,'eligible':eligible}).reset_index()
                for (persist,pol),v in t.groupby(['persistent','policy']):
                    sensitivity.append(dict(threshold_factor=factor,dwell_hours=dwell,persistent=persist,policy=pol,eligible=int(v.eligible.sum()),witnesses=int(v.witness.sum()),rate=v.witness.sum()/v.eligible.sum() if v.eligible.sum() else np.nan))
    allr=pd.concat(allrows,ignore_index=True); allr.to_csv(OUT/'E1_TEP_trace_replay.csv',index=False)
    pd.DataFrame(reports).to_csv(OUT/'E1_TEP_summary.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(OUT/'E3_TEP_sensitivity.csv',index=False)
    print(pd.DataFrame(reports).to_string(index=False))
if __name__=='__main__':main()
