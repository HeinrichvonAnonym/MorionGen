"""Sparse projected LM with a true-objective line search; no physical penalty changes."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.optimize import OptimizeResult


def solve(objective,x0,settings,progress=None):
    x=np.asarray(x0,float).copy();lower=np.tile(objective.lower,objective.n);upper=np.tile(objective.upper,objective.n)
    if x.shape!=lower.shape or np.any(x<lower) or np.any(x>upper):raise ValueError('Feasible source-only trajectory initialization required')
    max_nfev=int(settings['max_nfev']);mu=float(settings.get('initial_damping',1e-3));step_limit=float(settings.get('numerical_step_limit_rad',.25));nfev=1;njev=0;residual=objective.residual(x);cost=float(residual@residual);history=[];status=0;message='Objective evaluation budget exhausted'
    while nfev<max_nfev:
        jac=objective.jacobian(x);njev+=1;gradient=np.asarray(jac.T@residual).ravel();projected=gradient.copy()
        active=((x-lower<1e-9)&(gradient>0))|((upper-x<1e-9)&(gradient<0));projected[active]=0
        if np.max(abs(projected))<=settings['gtol']:status=1;message='Projected gradient tolerance reached';break
        norm=np.sqrt(np.asarray(jac.power(2).sum(axis=0)).ravel());scale=1/np.maximum(norm,1e-8);free=np.flatnonzero(~active);a=jac[:,free]@sparse.diags(scale[free]);g=scale[free]*gradient[free]
        normal=(a.T@a).tocsc();accepted=False;entry=dict(cost_before=cost,projected_gradient_max=float(abs(projected).max()),trials=[])
        for damping_trial in range(10):
            direction=np.zeros_like(x);direction[free]=scale[free]*spsolve(normal+mu*sparse.eye(len(free),format='csc'),-g)
            # Bound projection and a numerical trust step never modify the true
            # objective or the original coordinate domain.
            direction=np.clip(direction,-step_limit,step_limit);direction=np.clip(x+direction,lower,upper)-x;descent=float(gradient@direction)
            if not np.isfinite(direction).all() or descent>=0:
                direction=np.clip(x-gradient/np.maximum(norm**2,1e-12),lower,upper)-x;direction=np.clip(direction,-step_limit,step_limit);descent=float(gradient@direction)
            if descent<0:
                for backtrack in range(12):
                    if nfev>=max_nfev:break
                    alpha=2.**(-backtrack);trial=np.clip(x+alpha*direction,lower,upper);r=objective.residual(trial);nfev+=1;c=float(r@r)
                    entry['trials'].append(dict(damping=mu,alpha=alpha,cost=c))
                    if np.isfinite(c) and c<=cost+2e-4*alpha*descent:
                        old=cost;x=trial;residual=r;cost=c;accepted=True;mu=max(mu/3,1e-12);break
            if accepted or nfev>=max_nfev:break
            mu*=10
        entry.update(cost_after=cost,accepted=accepted);history.append(entry)
        if progress is not None:progress(dict(nfev=nfev,njev=njev,iterations=len(history),cost_m2=cost,projected_gradient_max=entry['projected_gradient_max']))
        if not accepted:
            if nfev<max_nfev:status=-2;message='No bounded actual-objective descent step found'
            break
        if old-cost<=settings['ftol']*max(old,1e-30):status=2;message='Relative actual-objective tolerance reached';break
        if np.linalg.norm(alpha*direction)<=settings['xtol']*(settings['xtol']+np.linalg.norm(x)):status=3;message='Step tolerance reached';break
    jac=objective.jacobian(x);njev+=1;g=np.asarray(jac.T@residual).ravel();g[((x-lower<1e-9)&(g>0))|((upper-x<1e-9)&(g<0))]=0
    return OptimizeResult(x=x,fun=residual,cost=cost/2,status=status,success=status>0,message=message,nfev=nfev,njev=njev,optimality=float(abs(g).max()),history=history)
