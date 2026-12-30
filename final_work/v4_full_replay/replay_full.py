"""Regenerate the 486 original raw TEP shards; independently compare each historical SHA-256.
Run from any directory with original inputs and pinned dependencies installed.
New receipts are not the lost original receipts; raw bytes are recovered only if hashes match.
"""
import os, sys, json, zipfile, hashlib, io, time, shutil
from pathlib import Path
from multiprocessing import get_context
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
PROJECT=BASE.parent
ARCHIVE=PROJECT/'inputs/RECOVER_MTS_N1_02c9eae19bed87f5_evidence.zip'
with zipfile.ZipFile(ARCHIVE) as z:
    manifest=json.loads(z.read('files_sha256.json'))
    assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in manifest.items())
    old_hash=json.loads(z.read('shard_manifest.json'))
    old_protocol=json.loads(z.read('protocol.json'))
    band=json.loads(z.read('band.json'))
    old_a=pd.read_csv(io.BytesIO(z.read('anchors.csv'))).set_index('anchor')
    old_b=pd.read_csv(io.BytesIO(z.read('branches.csv'))).set_index(['anchor','mode','policy'])
assert len(old_hash)==len(old_a)==486 and len(old_b)==5832
os.environ['RECOVER_PROFILE']='paper'
os.environ['RECOVER_ROOT']=str(HERE/'reconstructed')
nb=json.loads((BASE/'RECOVER_MTS_V4_01_Recovery_Portfolio_Optimization.ipynb').read_text())
ns={}
for cell in (2,4):
    exec(compile(''.join(nb['cells'][cell]['source']),f'original_v4_cell_{cell}','exec'),ns)
assert json.loads((ns['ROOT']/'protocol.json').read_text())==old_protocol
assert np.array_equal(ns['CENTER'],band['center']) and np.array_equal(ns['SCALE'],band['scale']) and ns['TH']==band['threshold']
jobs=list(ns['scenarios']())
assert len(jobs)==486
assert {ns['anchor_id'](*s[1:]) for s in jobs}==set(old_hash)
target=ns['ROOT']/'shards';target.mkdir(exist_ok=True)
# Only reuse previously regenerated shards whose actual bytes match historical hashes.
previous=BASE/'v4_replay/scratch_original/paper/n1_02c9eae19bed87f5/shards'
for aid,digest in old_hash.items():
    n=previous/(aid+'.npz');j=previous/(aid+'.json')
    if n.is_file() and j.is_file() and ns['sha'](n)==digest and not (target/n.name).exists():
        shutil.copy2(n,target/n.name);shutil.copy2(j,target/j.name)
def run_one(job):
    return ns['run_anchor'](*job)
def audit(receipt):
    a=receipt['anchor']; aid=a['anchor']; path=target/(aid+'.npz')
    digest=ns['sha'](path)
    assert digest==receipt['npz_sha256']
    A=old_a.loc[aid]
    acols=['phase','seed','fault','duration','eligible','outside']
    assert all(a[k]==A[k] for k in acols),aid
    err=float(np.max(np.abs(np.array([a[f'x{i:03d}'] for i in range(188)])-A[[f'x{i:03d}' for i in range(188)]].to_numpy(float))))
    assert err<1e-8 and abs(a['anchor_score']-A.anchor_score)<1e-10
    assert len(receipt['branches'])==12
    with np.load(path,allow_pickle=False) as raw:
        for b in receipt['branches']:
            old=old_b.loc[(aid,b['mode'],b['policy'])]
            assert all(b[k]==old[k] for k in ('outside','path_ok','dwell','witness','shutdown','steps')), (aid,b)
            pre=b['mode']+'__'+b['policy']+'__'
            d={k:raw[pre+k] for k in ('m','u','margin','shutdown','time','finite')}
            valid=len(d['m'])==2000 and d['finite'].all() and not d['shutdown'].any() and (d['margin']>=0).all() and ((d['u']>=-1e-9)&(d['u']<=100+1e-9)).all()
            z=d['m'][:,band['indices']];n=len(z)//100
            means=z[:100*n].reshape(n,100,6).mean(1)
            score=np.max(np.abs((means-np.array(band['center']))/np.array(band['scale'])),axis=1)
            dwell=len(score)==20 and bool(np.all(score[15:]<=band['threshold']))
            assert bool(valid)==b['path_ok'] and dwell==b['dwell'] and bool(valid and dwell and b['outside'])==b['witness']
    return dict(anchor=aid,original_sha256=old_hash[aid],regenerated_sha256=digest,byte_identical=digest==old_hash[aid],feature_max_abs_error=err,branches_verified=12,raw_bytes=path.stat().st_size)
if __name__=='__main__':
    begin=time.time(); rows=[]; workers=int(os.environ.get('RECOVER_WORKERS','8'))
    with get_context('fork').Pool(workers) as pool, (HERE/'verification_progress.jsonl').open('w',buffering=1) as progress:
        for receipt in pool.imap_unordered(run_one,jobs,chunksize=1):
            record=audit(receipt);rows.append(record);progress.write(json.dumps(record)+'\n')
            print(f"{len(rows)}/486 {record['anchor']} hash_match={record['byte_identical']} elapsed={time.time()-begin:.1f}s",flush=True)
    df=pd.DataFrame(rows).sort_values('anchor');df.to_csv(HERE/'verification.csv',index=False)
    summary=dict(anchors=len(df),branches_verified=int(df.branches_verified.sum()),byte_identical_shards=int(df.byte_identical.sum()),raw_bytes=int(df.raw_bytes.sum()),max_feature_error=float(df.feature_max_abs_error.max()),elapsed_s=time.time()-begin,source_archive=ARCHIVE.name)
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary,flush=True)
    assert summary['byte_identical_shards']==486, 'At least one regenerated shard differs from historical checksum'
