import numpy as np
from recover_mts.sim.synthetic import SyntheticProcessBackend
from recover_mts.recovery_v2 import Task, assess, batch_losses,project

def test_safe_abnormal_and_transient_and_dwell():
 b=SyntheticProcessBackend(); t=Task(3,5,.35); us=np.zeros((5,3)); prev=np.zeros(3)
 xs=np.ones((6,6))
 assert assess(xs,us,prev,b.spec,t)['safe'] and not assess(xs,us,prev,b.spec,t)['success']
 xs[3:]=0; assert assess(xs,us,prev,b.spec,t)['success']
 xs[1]=2;assert not assess(xs,us,prev,b.spec,t)['success']
 xs[1]=0;xs[5]=.5;assert not assess(xs,us,prev,b.spec,t)['success']

def test_anchor_slew_and_vectorized_scalar_agreement():
 b=SyntheticProcessBackend(); t=Task(3,5,.35); prev=np.array([.8,.2,-.5]);x=np.ones(6)*.3
 actions=np.zeros((5,3)); xs,us,_=b.simulate(x,actions,0,1,seed=42,prev_u=prev)
 assert np.allclose(us[0],[.45,0,-.15])
 assert not assess(xs,actions,prev,b.spec,t)['actuator_ok']
 loss,P=batch_losses(b,x,prev,actions[None],0,1,t,[42])
 assert np.allclose(P[0],us) and np.isclose(loss[0],assess(xs,us,prev,b.spec,t)['loss'])
