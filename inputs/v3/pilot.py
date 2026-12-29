"""A synthetic pilot, not confirmatory evidence. Run PYTHONPATH=src python pilot.py."""
import json, pathlib
import numpy as np
import pandas as pd
from recover_mts.sim.synthetic import SyntheticProcessBackend
from recover_mts.recovery_v2 import Task, assess, plan, linear_ridge_plan
b=SyntheticProcessBackend(noise_std=.015)
task=Task(24,32,.35)
rows=[]
for f in range(4):
 for severity in [.5,1.,1.5]:
  for anchor_seed in range(5):
   b.reset(seed=anchor_seed,fault_id=f,severity=severity,onset=0)
   for _ in range(8): b.step(b.spec.nominal_action)
   x,prev=b.x.copy(),b.prev_u.copy()
   for method in ['nominal','random','cem','linear_ridge']:
    actions=np.zeros((task.horizon,3)) if method=='nominal' else linear_ridge_plan(b,x,prev,f,severity,task) if method=='linear_ridge' else plan(b,x,prev,f,severity,task,method,1000+anchor_seed,[100,101])
    for evaluation_seed in [200,201,202,203]:
     xs,us,_=b.simulate(x,actions,f,severity,seed=evaluation_seed,prev_u=prev)
     rows.append(dict(fault=f,severity=severity,anchor=anchor_seed,method=method,seed=evaluation_seed,**assess(xs,us,prev,b.spec,task)))
df=pd.DataFrame(rows)
p=pathlib.Path('evidence');p.mkdir(exist_ok=True)
df.to_csv(p/'synthetic_rollouts.csv',index=False)
s=df.groupby('method').agg(rollouts=('success','size'),success=('success','sum'),safe=('safe','sum'),actuator_ok=('actuator_ok','sum'),mean_loss=('loss','mean')).reset_index()
s.to_csv(p/'synthetic_summary.csv',index=False)
df.groupby(['method','severity']).success.agg(['sum','size']).to_csv(p/'synthetic_by_severity.csv')
print(s.to_string(index=False))
