"""Simulation-only API smoke; no engineering recommendations or benchmark claims."""
import json
from pathlib import Path
import numpy as np
import tep_studio
from tep_studio import TennesseeEastmanProcess
p=TennesseeEastmanProcess()
m,i=p.reset(seed=42)
u=i['implemented_action'].copy(); d=i['disturbances'].copy()
s=p.snapshot()
def roll(action, disturbance):
    out=[]
    for _ in range(5):
        r=p.advance(action,control_interval=.001,disturbances=disturbance)
        out.append(np.r_[r.measurements,r.state])
    return np.array(out)
a=roll(u,d);p.restore(s);b=roll(u,d)
p.restore(s);u2=u.copy();u2[0]+=0.1;c=roll(u2,d)
p.restore(s);d2=d.copy();d2[0]=1;f=roll(u,d2)
result=dict(package=tep_studio.__version__,measurement_count=len(m),action_count=len(u),disturbance_count=len(d),nominal_replay_max_abs=float(np.max(np.abs(a-b))), intervention_branch_max_abs=float(np.max(np.abs(a-c))), disturbance_branch_max_abs=float(np.max(np.abs(a-f))),finite=bool(all(np.isfinite(z).all() for z in [a,b,c,f])))
result['pass']=bool(result['finite'] and result['nominal_replay_max_abs']<=1e-10 and result['intervention_branch_max_abs']>0 and result['disturbance_branch_max_abs']>0)
Path('evidence/tep_smoke.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
assert result['pass']
