"""Research-only recovery pilot: strict path safety and terminal target dwell."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Task:
    deadline: int
    horizon: int
    target_radius: float

def project(actions, prev, spec):
    p=np.asarray(prev,float).copy()
    out=[]
    for u in actions:
        p=np.clip(np.clip(u,p-spec.slew,p+spec.slew),spec.action_low,spec.action_high)
        out.append(p.copy())
    return np.array(out)

def assess(xs, us, prev, spec, task):
    xs,us,prev=map(lambda a:np.asarray(a,float),(xs,us,prev))
    if not (0<task.deadline<=task.horizon and task.target_radius>0):
        raise ValueError("invalid task")
    if xs.shape!=(task.horizon+1,spec.state_dim) or us.shape!=(task.horizon,spec.action_dim) or prev.shape!=(spec.action_dim,):
        raise ValueError("invalid rollout shapes")
    if not all(np.isfinite(a).all() for a in (xs,us,prev)):
        return dict(success=False,safe=False,actuator_ok=False,loss=1e9,settled=None)
    v=np.maximum(xs-spec.state_high,0)+np.maximum(spec.state_low-xs,0)
    du=np.diff(np.vstack([prev,us]),axis=0)
    actuator_ok=bool(np.all(us>=spec.action_low-1e-9) and np.all(us<=spec.action_high+1e-9) and np.all(np.abs(du)<=spec.slew+1e-9))
    target=np.maximum(np.abs(xs)-task.target_radius,0)
    good=np.all(target<=1e-9,axis=1)
    suffix=np.logical_and.accumulate(good[::-1])[::-1]
    settled=int(np.flatnonzero(suffix)[0]) if suffix.any() else None
    safe=bool(not np.any(v>1e-9))
    success=bool(safe and actuator_ok and settled is not None and settled<=task.deadline)
    loss=float(100*v.max()+100*(not actuator_ok)+12*target[task.deadline:].max()+target[task.deadline:].mean()+.002*np.mean(us**2))
    return dict(success=success,safe=safe,actuator_ok=actuator_ok,loss=loss,settled=settled)

def batch_losses(b, x, prev, candidates, f, severity, task, seeds):
    # Vectorized common-random-number comparison; same disturbance realization for each candidate.
    N,T,M=candidates.shape
    P=np.array([project(u,prev,b.spec) for u in candidates])
    losses=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        X=np.broadcast_to(x,(N,len(x))).copy()
        safety=np.maximum(np.maximum(X-b.spec.state_high,b.spec.state_low-X),0).max(1)
        target_max=np.zeros(N); target_sum=np.zeros(N)
        for t in range(T):
            U=P[:,t]
            X=X@b.A.T+U@b.B.T+np.einsum('nm,mij,nj->ni',U,b.N,X)+.025*np.tanh(np.roll(X,1,axis=1)*X)+severity*b.fault_vectors[f]+rng.normal(0,b.noise_std,len(x))
            safety=np.maximum(safety,np.maximum(np.maximum(X-b.spec.state_high,b.spec.state_low-X),0).max(1))
            if t+1>=task.deadline:
                V=np.maximum(np.abs(X)-task.target_radius,0)
                target_max=np.maximum(target_max,V.max(1)); target_sum+=V.mean(1)
        losses.append(100*safety+12*target_max+target_sum/(T-task.deadline+1)+.002*np.mean(P**2,axis=(1,2)))
    return np.mean(losses,axis=0),P

def plan(b,x,prev,f,severity,task,method,seed,seeds,pop=48,iters=5):
    rng=np.random.default_rng(seed)
    T,M=task.horizon,b.spec.action_dim
    mean=np.zeros((T,M)); std=np.ones((T,M))*.75
    best=np.zeros_like(mean); best_loss=float('inf')
    for _ in range(iters):
        # Piecewise-constant proposals reduce search dimensionality; keep identical parameterization.
        means=mean[::4]; scales=std[::4]
        controls=rng.normal(means,scales,size=(pop,len(means),M))
        candidates=np.repeat(controls,4,axis=1)[:,:T]
        candidates[0]=best
        loss,P=batch_losses(b,x,prev,candidates,f,severity,task,seeds)
        j=int(np.argmin(loss))
        if loss[j]<best_loss: best,best_loss=P[j].copy(),float(loss[j])
        if method=='cem':
            elite=P[np.argsort(loss)[:max(4,pop//8)]]
            mean=.3*mean+.7*elite.mean(0)
            std=np.maximum(.12,.3*std+.7*elite.std(0))
        elif method!='random': raise ValueError(method)
    return best

def linear_ridge_plan(b,x,prev,f,severity,task):
    """Diagnostic known-model baseline: linear affine dynamics, no noise or nonlinear terms."""
    T=task.horizon; D=b.spec.state_dim; M=b.spec.action_dim
    X=np.asarray(x).copy(); G=np.zeros((D,T*M)); rows=[]; ys=[]
    for t in range(T):
        X=b.A@X+severity*b.fault_vectors[f]
        G=b.A@G
        G[:,t*M:(t+1)*M]=b.B
        w=1. if t+1>=task.deadline else .2
        rows.append(w*G.copy());ys.append(-w*X.copy())
    diff=np.eye(T*M)-np.eye(T*M,k=-M)
    rhs=np.zeros(T*M);rhs[:M]=prev
    A=np.vstack([*rows,.2*np.eye(T*M),.4*diff])
    y=np.concatenate([*ys,np.zeros(T*M),.4*rhs])
    u=np.linalg.lstsq(A,y,rcond=None)[0].reshape(T,M)
    return project(u,prev,b.spec)
