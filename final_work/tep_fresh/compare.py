import pandas as pd,numpy as np,json
from pathlib import Path
P=Path(__file__).resolve().parent
original=P.parents[1]/'inputs/v3/evidence/tep_v3'
fresh=P/'evidence/tep_v3';rows=[]
for tag in ['main','fine','fine_positive']:
    for kind in ['anchors','rollouts','nominal','score_traces']:
        ext='.csv.gz' if kind=='score_traces' else '.csv'
        fn=f'{tag}_{kind}{ext}'
        a=pd.read_csv(original/fn);b=pd.read_csv(fresh/fn);assert a.shape==b.shape and list(a)==list(b)
        num=a.select_dtypes(include=np.number).columns
        others=a.columns.difference(num)
        diff=sum(int((a[c].fillna('NA')!=b[c].fillna('NA')).sum()) for c in others)
        x=a[num].to_numpy(float);y=b[num].to_numpy(float)
        assert np.array_equal(np.isnan(x),np.isnan(y))
        maxerr=float(np.nanmax(np.abs(x-y))) if x.size else 0.
        assert diff==0 and np.allclose(x,y,rtol=1e-11,atol=1e-12,equal_nan=True),(tag,kind,diff,maxerr)
        rows.append(dict(tag=tag,table=kind,rows=len(a),non_numeric_disagreements=diff,max_numeric_abs_error=maxerr))
pd.DataFrame(rows).to_csv(P/'comparison.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
