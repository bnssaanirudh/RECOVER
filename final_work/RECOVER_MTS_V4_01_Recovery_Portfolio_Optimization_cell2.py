CODE_SHA='26abdeb18175f800eabb73b0f690ab51d101bab4da4fe21a5487ed58c92ff448'
import os, sys, json, hashlib, time, tempfile, zipfile, math, itertools, platform
from pathlib import Path
from copy import deepcopy
from collections import defaultdict
import numpy as np
import pandas as pd
from importlib.metadata import version
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy.stats import beta
import matplotlib.pyplot as plt

def canonical(x): return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def atomic_bytes(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=p.parent,prefix=p.name+'.')
    try:
        with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.replace(tmp,p)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
def atomic_json(p,x):atomic_bytes(p,canonical(x))
def atomic_npz(p,**arrays):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=p.parent,prefix=p.name+'.')
    try:
        with os.fdopen(fd,'wb') as f:np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
        os.replace(tmp,p)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
def atomic_csv(p,df):atomic_bytes(p,df.to_csv(index=False).encode())
def environment(names):return {'python':platform.python_version(),**{n:version(n) for n in names}}
def zip_evidence(root,files,out):
    root=Path(root);out=Path(out);files=sorted(set(files))
    manifest={n:sha(root/n) for n in files}
    atomic_json(root/'files_sha256.json',manifest)
    tmp=out.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for n in files+['files_sha256.json']:z.write(root/n,n)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        for n,h in manifest.items(): assert hashlib.sha256(z.read(n)).hexdigest()==h
    os.replace(tmp,out)
    return out
def load_evidence(path):
    with zipfile.ZipFile(path) as z:
        assert len(z.namelist())==len(set(z.namelist()))
        manifest=json.loads(z.read('files_sha256.json'))
        assert set(z.namelist())==set(manifest)|{'files_sha256.json'}
        blobs={n:z.read(n) for n in manifest}
        for n,b in blobs.items():
            if hashlib.sha256(b).hexdigest()!=manifest[n]:raise RuntimeError('hash mismatch '+n)
    return blobs
def rate_ci_seed(df, col, seed='seed', B=2000):
    # Paired comparisons resample whole seed clusters, descriptive conditional on fault families.
    if len(df)==0:return (None,None,None)
    clusters=df.groupby(seed)[col].agg(['sum','size']).to_numpy(float)
    rng=np.random.default_rng(743)
    ix=rng.integers(len(clusters),size=(B,len(clusters)))
    v=clusters[ix].sum(axis=1);rho=v[:,0]/v[:,1]
    return (float(df[col].mean()),float(np.quantile(rho,.025)),float(np.quantile(rho,.975)))
