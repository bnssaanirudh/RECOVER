from __future__ import annotations
import numpy as np

def _cp():
    try:
        import cvxpy as cp
        return cp
    except ImportError as e:
        raise RuntimeError(
            "SCP planning requires cvxpy. In Colab run notebook 00, which installs "
            "requirements-colab.txt, before running planner notebooks."
        ) from e

def scp_plan(model, x0, spec, horizon=30, deadline=20, max_iters=12,
             trust_u=0.45, trust_x=2.0, virtual_penalty=1000.0,
             recovery_decay=0.85, recovery_margin=0.05, solver="OSQP"):
    cp=_cp()
    d=spec.state_dim; m=spec.action_dim
    ubar=np.tile(spec.nominal_action,(horizon,1))
    xbar=model.rollout(x0,ubar)
    x0=np.asarray(x0,float)
    vup=np.maximum(x0-spec.state_high,0)
    vlo=np.maximum(spec.state_low-x0,0)
    ulo=np.tile(spec.action_low,(horizon,1))
    uhi=np.tile(spec.action_high,(horizon,1))
    last=None
    for it in range(max_iters):
        X=cp.Variable((horizon+1,d))
        U=cp.Variable((horizon,m))
        V=cp.Variable((horizon,d))
        cons=[X[0]==x0, U>=ulo, U<=uhi,
              cp.abs(U[0]-spec.nominal_action)<=spec.slew]
        for t in range(1,horizon):
            cons.append(cp.abs(U[t]-U[t-1])<=spec.slew)
        for t in range(horizon):
            A,B,c=model.linearize(xbar[t],ubar[t])
            cons.append(X[t+1] == A@X[t] + B@U[t] + c + V[t])
            cons.append(cp.norm_inf(U[t]-ubar[t])<=trust_u)
            cons.append(cp.norm_inf(X[t]-xbar[t])<=trust_x)
            decay=recovery_decay**(t+1)
            cons.append(X[t+1] <= spec.state_high + decay*vup)
            cons.append(X[t+1] >= spec.state_low - decay*vlo)
            if t+1 >= deadline:
                cons.append(X[t+1] <= spec.state_high-recovery_margin)
                cons.append(X[t+1] >= spec.state_low+recovery_margin)
        effort=cp.sum_squares(U-np.tile(spec.nominal_action,(horizon,1)))
        smooth=cp.sum_squares(U[1:]-U[:-1]) if horizon>1 else 0
        obj=cp.Minimize(effort + 0.2*smooth + virtual_penalty*cp.norm1(V))
        prob=cp.Problem(obj,cons)
        try:
            prob.solve(solver=solver, warm_start=True, verbose=False, max_iter=20000)
        except Exception:
            prob.solve(solver="CLARABEL", verbose=False)
        if U.value is None:
            return {"status":str(prob.status),"feasible":False,"iterations":it+1}
        u_new=np.asarray(U.value)
        x_exact=model.rollout(x0,u_new)
        virtual=float(np.sum(np.abs(V.value))) if V.value is not None else np.inf
        delta=float(np.max(np.abs(u_new-ubar)))
        ubar=u_new; xbar=x_exact
        lo=spec.state_low+recovery_margin; hi=spec.state_high-recovery_margin
        exact_safe=bool(np.all(x_exact[deadline:]>=lo) and np.all(x_exact[deadline:]<=hi))
        last={"status":str(prob.status),"actions":u_new,"xs":x_exact,"virtual_l1":virtual,
              "delta_u":delta,"exact_safe":exact_safe,"iterations":it+1}
        if exact_safe and virtual < 1e-4 and delta < 1e-3:
            last["feasible"]=True
            return last
    if last is None:
        return {"status":"failed","feasible":False,"iterations":0}
    last["feasible"]=bool(last["exact_safe"] and last["virtual_l1"]<1e-3)
    return last
