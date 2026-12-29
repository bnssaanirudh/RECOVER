from __future__ import annotations
import numpy as np

def _cp():
    try:
        import cvxpy as cp
        return cp
    except ImportError as e:
        raise RuntimeError(
            "Outer certification requires cvxpy. In Colab run notebook 00, which "
            "installs requirements-colab.txt, before running certificate notebooks."
        ) from e

def outer_lp_recoverability(model, x0, spec, horizon=30, deadline=20,
                            state_bound_padding=3.0, recovery_decay=0.85,
                            recovery_margin=0.05, solver="HIGHS"):
    """McCormick outer relaxation of the bilinear dynamics.

    Infeasible => original bounded bilinear model is infeasible under the same
    valid state/action bounds. Feasible => unknown, not proof of true feasibility.
    Numerical failure => unknown.
    """
    cp=_cp()
    d=spec.state_dim; m=spec.action_dim
    x0=np.asarray(x0,float)
    xL=spec.state_low-state_bound_padding
    xU=spec.state_high+state_bound_padding
    uL=spec.action_low; uU=spec.action_high
    X=cp.Variable((horizon+1,d))
    U=cp.Variable((horizon,m))
    Y=cp.Variable((horizon,m,d))
    cons=[
        X[0]==x0,
        X>=np.tile(xL,(horizon+1,1)),
        X<=np.tile(xU,(horizon+1,1)),
        U>=np.tile(uL,(horizon,1)),
        U<=np.tile(uU,(horizon,1)),
        cp.abs(U[0]-spec.nominal_action)<=spec.slew
    ]
    for t in range(1,horizon):
        cons.append(cp.abs(U[t]-U[t-1])<=spec.slew)
    vup=np.maximum(x0-spec.state_high,0)
    vlo=np.maximum(spec.state_low-x0,0)
    for t in range(horizon):
        for mm in range(m):
            for j in range(d):
                y=Y[t,mm,j]; u=U[t,mm]; x=X[t,j]
                ul,uu=float(uL[mm]),float(uU[mm])
                xl,xu=float(xL[j]),float(xU[j])
                cons += [
                    y >= ul*x + xl*u - ul*xl,
                    y >= uu*x + xu*u - uu*xu,
                    y <= uu*x + xl*u - uu*xl,
                    y <= ul*x + xu*u - ul*xu,
                ]
        dyn = model.K @ X[t] + model.B @ U[t] + model.c
        for mm in range(m):
            dyn = dyn + model.N[mm] @ Y[t,mm]
        cons.append(X[t+1]==dyn)
        decay=recovery_decay**(t+1)
        cons.append(X[t+1] <= spec.state_high + decay*vup)
        cons.append(X[t+1] >= spec.state_low - decay*vlo)
        if t+1 >= deadline:
            cons.append(X[t+1] <= spec.state_high-recovery_margin)
            cons.append(X[t+1] >= spec.state_low+recovery_margin)
    prob=cp.Problem(cp.Minimize(0),cons)
    try:
        prob.solve(solver=solver, verbose=False)
    except Exception:
        try:
            prob.solve(solver="CLARABEL", verbose=False)
        except Exception as e:
            return {
                "status":f"numerical_failure:{type(e).__name__}",
                "certified_unrecoverable":False,
                "outer_feasible":False,
            }
    status=str(prob.status)
    infeasible=status == "infeasible"
    feasible=status in {"optimal","optimal_inaccurate"} and X.value is not None
    return {
        "status":status,
        "certified_unrecoverable":False,
        "numerical_outer_infeasible":bool(infeasible),
        "scope":"legacy surrogate only; no independently checked certificate",
        "outer_feasible":bool(feasible),
    }
