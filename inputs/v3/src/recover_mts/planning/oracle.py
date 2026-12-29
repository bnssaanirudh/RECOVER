from __future__ import annotations
import numpy as np

def _expand_segments(seg, horizon):
    seg=np.asarray(seg)
    reps=int(np.ceil(horizon/len(seg)))
    return np.repeat(seg,reps,axis=0)[:horizon]

def _score(xs, us, spec, margin=0.05):
    lo=spec.state_low+margin
    hi=spec.state_high-margin
    viol=np.maximum(xs[1:]-hi,0)+np.maximum(lo-xs[1:],0)
    terminal=np.sum(viol[-5:])
    total=np.sum(viol)
    effort=0.01*np.sum(us**2)
    return float(terminal*20 + total + effort)

def cem_oracle(backend, x0, fault_id, severity, start_t, onset,
               horizon=30, population=128, elite_frac=0.15, iterations=10,
               control_segments=6, seed=0, margin=0.05):
    rng=np.random.default_rng(seed)
    m=backend.spec.action_dim
    mu=np.tile(backend.spec.nominal_action,(control_segments,1))
    sigma=np.tile((backend.spec.action_high-backend.spec.action_low)/2,(control_segments,1))
    n_elite=max(2,int(population*elite_frac))
    best=None
    for it in range(iterations):
        cand=rng.normal(mu,sigma,size=(population,control_segments,m))
        cand=np.clip(cand,backend.spec.action_low,backend.spec.action_high)
        scores=[]
        for i in range(population):
            actions=_expand_segments(cand[i],horizon)
            xs,us,safe=backend.simulate(x0,actions,fault_id,severity,start_t=start_t,seed=seed*10000+it*population+i,onset=onset)
            s=_score(xs,us,backend.spec,margin)
            scores.append(s)
            if best is None or s<best["score"]:
                best={"score":s,"actions":actions,"xs":xs,"us":us}
        idx=np.argsort(scores)[:n_elite]
        elite=cand[idx]
        mu=elite.mean(axis=0)
        sigma=np.maximum(elite.std(axis=0),0.03)
    lo=backend.spec.state_low+margin; hi=backend.spec.state_high-margin
    recovered=bool(np.all(best["xs"][-5:]>=lo) and np.all(best["xs"][-5:]<=hi))
    best["recovered"]=recovered
    return best
