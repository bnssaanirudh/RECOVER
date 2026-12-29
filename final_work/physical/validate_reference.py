"""Independent reference checks against Johansson (2000), Eq. (1)-(6), pp. 457-458.
The published lab operating points and time constants are rounded.
No digitized experimental trajectories are used. Numerical/structural checks only.
"""
import ast,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.integrate import solve_ivp
P=Path(__file__).resolve().parent;root=P.parents[1]
# Read just the existing function body, avoiding regeneration of experiment data.
tree=ast.parse((root/'stage/tank_cpu.py').read_text())
fun=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='rhs')
def reference(h,volt,A,a,k,gamma,eff):
    # Scalar implementation of the published balances, separately written.
    q=[float(volt[i])*float(k[i])*float(eff[i]) for i in range(2)]
    o=[float(a[i])*np.sqrt(2*981*max(0,float(h[i]))) for i in range(4)]
    return np.array([(-o[0]+o[2]+gamma[0]*q[0])/A[0],
                     (-o[1]+o[3]+gamma[1]*q[1])/A[1],
                     (-o[2]+(1-gamma[1])*q[1])/A[2],
                     (-o[3]+(1-gamma[0])*q[0])/A[3]])
A=np.array([28.,32.,28.,32.]);a=np.array([.071,.057,.071,.057])
records=[];rng=np.random.default_rng(29001);point_rows=[]
for label,h,u,k,gam,Ts,G in [
 ('P_minus',[12.4,12.7,1.8,1.4],[3.,3.],[3.33,3.35],[.70,.60],[62,90,23,30],[[2.6,1.5],[1.4,2.8]]),
 ('P_plus',[12.6,13.0,4.8,4.9],[3.15,3.15],[3.14,3.29],[.43,.34],[63,91,39,56],[[1.5,2.5],[2.5,1.6]])]:
    h=np.array(h);u=np.array(u);k=np.array(k);gam=np.array(gam);Ts=np.array(Ts);G=np.array(G)
    q=k*u; flows=np.array([gam[0]*q[0]+(1-gam[1])*q[1],gam[1]*q[1]+(1-gam[0])*q[0],(1-gam[1])*q[1],(1-gam[0])*q[0]])
    eq=(flows/a)**2/(2*981)
    tt=(A/a)*np.sqrt(2*h/981); dc=.5*np.array([[tt[0]*gam[0]*k[0]/A[0],tt[0]*(1-gam[1])*k[1]/A[0]],[tt[1]*(1-gam[0])*k[0]/A[1],tt[1]*gam[1]*k[1]/A[1]]])
    # Nominal gain reference is Eq. (5)-(6), with rounded publication values.
    for j in range(4):point_rows.append(dict(point=label,tank=j+1,published_level_cm=h[j],analytic_equilibrium_cm=eq[j],level_error_cm=eq[j]-h[j],published_time_constant_s=Ts[j],analytic_time_constant_s=tt[j],time_constant_error_s=tt[j]-Ts[j]))
    ns={'np':np,'A':A[None,:],'a':a[None,:],'k':k[None,:],'g':gam[None,:]}
    exec(compile(ast.Module(body=[fun],type_ignores=[]),'existing_rhs','exec'),ns)
    def existing(h,u,eff):return ns['rhs'](np.array(h)[None,:],np.array(u)[None,:],np.array([0]),np.asarray(eff)[None,:])[0]
    assert np.max(np.abs(reference(eq,u,A,a,k,gam,np.ones(2))))<1e-12
    derivative_errors=[];mass_errors=[];traj_errors=[]
    for i in range(1000):
        state=rng.uniform(.1,19,4);volt=rng.uniform(0,5,2);eff=rng.uniform(.35,1,2)
        d1=reference(state,volt,A,a,k,gam,eff);d2=existing(state,volt,eff)
        derivative_errors.append(np.max(np.abs(d1-d2)))
        external_in=(k*volt*eff).sum();external_out=(a[:2]*np.sqrt(2*981*state[:2])).sum()
        mass_errors.append(abs(A@d2-(external_in-external_out)))
    # Simulated small perturbations at operating point, same solver but independent RHS.
    for j in range(10):
        v=u+rng.uniform(-.25,.25,2);initial=eq+rng.uniform(-.2,.2,4);t=np.arange(0,121,2)
        s1=solve_ivp(lambda _,s:reference(s,v,A,a,k,gam,[1,1]),(0,120),initial,t_eval=t,rtol=1e-10,atol=1e-12)
        s2=solve_ivp(lambda _,s:existing(s,v,[1,1]),(0,120),initial,t_eval=t,rtol=1e-10,atol=1e-12)
        assert s1.success and s2.success
        traj_errors.append(np.max(np.abs(s1.y-s2.y)))
    records.append(dict(point=label,gamma_sum=float(gam.sum()),equilibrium_level_max_abs_error_cm=float(np.max(abs(eq-h))),published_time_constant_max_abs_error_s=float(np.max(abs(tt-Ts))),published_dc_gain_max_abs_error_V_per_V=float(np.max(abs(dc-G))),reference_rhs_comparisons=len(derivative_errors),max_rhs_disagreement_cm_per_s=float(max(derivative_errors)),max_volume_balance_residual_cm3_per_s=float(max(mass_errors)),trajectory_comparisons=len(traj_errors),max_trajectory_disagreement_cm=float(max(traj_errors)),nominal_published_level_derivative_max_cm_per_s=float(max(abs(reference(h,u,A,a,k,gam,[1,1]))))))
# Additional analytic single tank drainage oracle: upper tank with pump switched off, never runs dry over tested horizon.
for label,Ai,ai,h0 in [('tank3',28.,.071,5.),('tank4',32.,.057,5.)]:
    t=np.linspace(0,20,41);analytic=(np.sqrt(h0)-ai/Ai*np.sqrt(2*981)*t/2)**2
    res=solve_ivp(lambda _,h:-ai/Ai*np.sqrt(2*981*np.maximum(h,0)),(0,20),[h0],t_eval=t,rtol=1e-10,atol=1e-12)
    records.append(dict(point=label,analytic_drain_max_abs_error_cm=float(np.max(abs(res.y[0]-analytic)))))
pd.DataFrame(point_rows).to_csv(P/'published_operating_points.csv',index=False)
pd.DataFrame(records).to_csv(P/'validation.csv',index=False);(P/'summary.json').write_text(json.dumps(records,indent=2));print(pd.DataFrame(records).to_string(index=False))
assert all(x['max_rhs_disagreement_cm_per_s']<1e-12 and x['max_volume_balance_residual_cm3_per_s']<1e-12 for x in records[:2])
