"""Gross-earnings reconstruction and explicitly diagnosed minimum-quantile fits."""
from dataclasses import dataclass
import math
import warnings
from functools import cached_property

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq,least_squares,minimize
from scipy.special import betainc,betaincinv,expit,ndtr,ndtri
from scipy.stats import gamma,lomax


@dataclass
class Distribution:
    kind: str
    parameters: object
    probabilities: object=None
    tails: tuple=(1.,2.)

    @cached_property
    def interpolator(self):
        return PchipInterpolator(self.parameters,self.probabilities,extrapolate=False)

    def cdf(self,x):
        x=np.asarray(x,dtype=float);positive=np.maximum(x,np.finfo(float).tiny)
        with np.errstate(over='ignore',divide='ignore',invalid='ignore'):
            if self.kind=='lognormal':
                median,sigma=self.parameters;value=ndtr(np.log(positive/median)/sigma)
            elif self.kind=='gb2':
                a,b,p,q=self.parameters;value=betainc(p,q,expit(a*(np.log(positive)-math.log(b))))
            elif self.kind in ['linear','pchip']:
                knots=np.asarray(self.parameters);probs=np.asarray(self.probabilities)
                value=np.interp(positive,knots,probs) if self.kind=='linear' else self.interpolator(positive)
                value=np.where(positive<knots[0],probs[0]*(positive/knots[0])**self.tails[0],value)
                value=np.where(positive>knots[-1],1-(1-probs[-1])*(knots[-1]/positive)**self.tails[1],value)
            elif self.kind=='gamma':value=gamma.cdf(positive,self.parameters[0],scale=self.parameters[1])
            elif self.kind=='shifted_lomax':
                shift,scale,shape=self.parameters;value=lomax.cdf(positive-shift,shape,scale=scale)
            elif self.kind=='mixture':
                weights,components=self.parameters;value=sum(w*d.cdf(x) for w,d in zip(weights,components))
            else:raise ValueError(self.kind)
        value=np.where(x<=0,0.,value)
        return float(value) if value.ndim==0 else value

    def ppf(self,p):
        p=np.asarray(p,dtype=float)
        with np.errstate(over='ignore',divide='ignore',invalid='ignore'):
            if self.kind=='lognormal':value=self.parameters[0]*np.exp(self.parameters[1]*ndtri(p))
            elif self.kind=='gb2':
                a,b,shape1,shape2=self.parameters;z=betaincinv(shape1,shape2,p)
                value=b*np.exp((np.log(z)-np.log1p(-z))/a)
            elif self.kind=='gamma':value=gamma.ppf(p,self.parameters[0],scale=self.parameters[1])
            elif self.kind=='shifted_lomax':
                shift,scale,shape=self.parameters;value=shift+lomax.ppf(p,shape,scale=scale)
            else:
                def single(prob):
                    if prob<=0:return 0.
                    if prob>=1:return np.inf
                    if self.kind in ['linear','pchip']:
                        q=np.asarray(self.parameters);ps=np.asarray(self.probabilities)
                        matches=np.flatnonzero(ps==prob)
                        if len(matches):return float(q[matches[0]])
                        if prob<ps[0]:return q[0]*(prob/ps[0])**(1/self.tails[0])
                        if prob>ps[-1]:return q[-1]*((1-ps[-1])/(1-prob))**(1/self.tails[1])
                        if self.kind=='linear':return float(np.interp(prob,ps,q))
                        return brentq(lambda x:self.cdf(x)-prob,q[0],q[-1],xtol=1e-8,rtol=1e-13)
                    low,high=1.,1e6
                    while self.cdf(low)>prob:low/=10
                    while self.cdf(high)<prob:high*=10
                    return math.exp(brentq(lambda z:self.cdf(math.exp(z))-prob,math.log(low),math.log(high),xtol=1e-13))
                value=np.array([single(v) for v in p.reshape(-1)]).reshape(p.shape)
        return float(value) if value.ndim==0 else value


def minimax(lower,upper,estimate):
    if lower>upper:raise ValueError('Reversed identification interval')
    midpoint=(lower+upper)/2;radius=(upper-lower)/2
    worst=max(abs(estimate-lower),abs(estimate-upper))
    return dict(midpoint=midpoint,midpoint_worst_absolute=radius,midpoint_worst_squared=radius**2,
                worst_absolute=worst,excess_worst_absolute=worst-radius)


def compatibility(model,probs,quantiles,epsilon=.5,tolerance=1e-8):
    q=np.asarray(quantiles);p=np.asarray(probs)
    lo=model.cdf(q-epsilon);hi=model.cdf(q+epsilon)
    violation=float(max(0.,np.max(lo-p),np.max(p-hi)))
    return violation<=tolerance,violation


def theta_model(kind,theta):
    return Distribution(kind,[math.exp(theta[0]),math.exp(theta[1])]) if kind=='lognormal' else Distribution(kind,np.exp(theta).tolist())


def parameter_bounds(kind,median,cfg):
    if kind=='lognormal':return np.array([math.log(median)-4,math.log(.03)]),np.array([math.log(median)+4,math.log(3)])
    g=cfg['gb2']
    return np.log([g['a_bounds'][0],median*math.exp(-g['log_b_radius']),g['p_q_bounds'][0],g['p_q_bounds'][0]]),np.log([g['a_bounds'][1],median*math.exp(g['log_b_radius']),g['p_q_bounds'][1],g['p_q_bounds'][1]])


def fit(kind,probs,quantiles,cfg):
    p=np.asarray(probs);q=np.asarray(quantiles);target=np.log(q);median=float(np.interp(.5,p,q))
    if kind in ['linear','pchip']:
        return Distribution(kind,q.tolist(),p.tolist(),tuple(cfg['tail_primary'])),dict(success=True,status='exact_interpolation',objective=0.,parameters=q.tolist(),starts=[])
    lower,upper=parameter_bounds(kind,median,cfg)
    if kind=='lognormal':
        slope,intercept=np.polyfit(ndtri(p),target,1)
        starts=[np.array([intercept,math.log(max(.03,slope))])]
    else:starts=[np.log([a,median,sp,sq]) for a,sp,sq in cfg['gb2']['starts']]
    records=[];solutions=[]
    def residual(theta):
        values=theta_model(kind,theta).ppf(p)
        if not np.isfinite(values).all() or np.any(values<=0):return np.full(len(p),1e3)
        return np.log(values)-target
    for i,start in enumerate(starts):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                result=least_squares(residual,np.clip(start,lower+1e-8,upper-1e-8),bounds=(lower,upper),
                    max_nfev=cfg['gb2']['max_nfev'],ftol=1e-11,xtol=1e-11,gtol=1e-11)
            objective=float(np.mean(result.fun**2));singular=np.linalg.svd(result.jac,compute_uv=False)
            condition=float(singular[0]/singular[-1]) if singular[-1]>0 else np.inf
            boundary=bool(np.min(np.minimum(result.x-lower,upper-result.x))<1e-4)
            record=dict(start=i,success=bool(result.success),status=int(result.status),message=result.message,nfev=result.nfev,
                objective=objective,jacobian_condition=condition,boundary=boundary,parameters=theta_model(kind,result.x).parameters,
                warnings='; '.join(str(w.message) for w in caught))
            if result.success and np.isfinite(objective):solutions.append((objective,result.x,record))
        except Exception as error:record=dict(start=i,success=False,status=-1,message=str(error),objective=None)
        records.append(record)
    if not solutions:return None,dict(success=False,status='all_starts_failed',objective=None,parameters=None,starts=records)
    objective,theta,best=min(solutions,key=lambda s:s[0]);near=[s for s in solutions if s[0]<=objective+1e-8]
    spread=float(np.max(np.ptp(np.array([s[1] for s in near]),axis=0))) if near else 0.
    return theta_model(kind,theta),dict(success=True,status='converged_boundary' if best['boundary'] else 'converged',
        objective=objective,parameters=theta_model(kind,theta).parameters,starts=records,jacobian_condition=best['jacobian_condition'],
        boundary=best['boundary'],near_optimal_log_parameter_spread=spread,weak_parameter_identification=best['jacobian_condition']>1e8 or spread>2)


def joint_fit(kind,probs,aggregate,male,female,weight,cfg,constrained=False,initial_models=None,epsilon=.5):
    """Nuisance aggregate log quantiles keep the joint MQD objective explicit."""
    p=np.asarray(probs);a=np.asarray(aggregate);m=np.asarray(male);f=np.asarray(female)
    if initial_models is None:dm,rm=fit(kind,p,m,cfg);df,rf=fit(kind,p,f,cfg)
    else:dm,df=initial_models
    if dm is None or df is None:return None,dict(success=False,status='component_fit_failed',starts=[])
    tm=np.log(dm.parameters);tf=np.log(df.parameters)
    lm,um=parameter_bounds(kind,np.interp(.5,p,m),cfg);lf,uf=parameter_bounds(kind,np.interp(.5,p,f),cfg)
    n=len(tm);lo=np.r_[lm,lf,np.log(a-epsilon) if constrained else np.log(a)-2]
    hi=np.r_[um,uf,np.log(a+epsilon) if constrained else np.log(a)+2]
    def models(x):return theta_model(kind,x[:n]),theta_model(kind,x[n:2*n])
    def objective(x):
        male_model,female_model=models(x)
        q=np.r_[male_model.ppf(p),female_model.ppf(p)]
        if not np.isfinite(q).all() or np.any(q<=0):return 1e6
        return float(np.mean(np.r_[np.log(q)-np.log(np.r_[m,f]),x[2*n:]-np.log(a)]**2))
    def equality(x):
        mm,fm=models(x);threshold=np.exp(x[2*n:]);return (1-weight)*mm.cdf(threshold)+weight*fm.cdf(threshold)-p
    def inequalities(x):
        mm,fm=models(x)
        return np.r_[p-mm.cdf(m-epsilon),mm.cdf(m+epsilon)-p,p-fm.cdf(f-epsilon),fm.cdf(f+epsilon)-p]
    constraints=[dict(type='eq',fun=equality)]
    if constrained:constraints.append(dict(type='ineq',fun=inequalities))
    initial_mix=Distribution('mixture',([1-weight,weight],[dm,df]))
    starts=[];solutions=[]
    for i in range(cfg['joint_starts']):
        offset=(i-(cfg['joint_starts']-1)/2)*.08
        start=np.r_[tm+offset,tf-offset,np.log(initial_mix.ppf(p))]
        try:
            with warnings.catch_warnings(record=True) as caught:
                result=minimize(objective,np.clip(start,lo,hi),method='SLSQP',bounds=list(zip(lo,hi)),
                    constraints=constraints,options={'maxiter':cfg['joint_maxiter'],'ftol':1e-12})
            eq=float(np.max(np.abs(equality(result.x))));ineq=float(max(0,-np.min(inequalities(result.x)))) if constrained else 0.
            valid=bool(result.success and eq<1e-8 and ineq<1e-8)
            record=dict(start=i,success=valid,optimizer_success=bool(result.success),status=int(result.status),message=result.message,
                objective=float(result.fun),equality_residual=eq,inequality_violation=ineq,nit=result.nit,
                warnings='; '.join(str(w.message) for w in caught))
            if valid:solutions.append((float(result.fun),result.x,record))
        except Exception as error:record=dict(start=i,success=False,status=-1,message=str(error))
        starts.append(record)
    if not solutions:return None,dict(success=False,status='numerical_failure_not_proven_infeasibility',constrained=constrained,starts=starts,proven_infeasible=False)
    objective_value,x,best=min(solutions,key=lambda s:s[0]);mm,fm=models(x)
    return Distribution('mixture',([1-weight,weight],[mm,fm])),dict(success=True,status='numerically_feasible' if constrained else 'joint_approximate_MQD',
        objective=objective_value,constrained=constrained,parameters=[mm.parameters,fm.parameters],starts=starts,proven_infeasible=False)


def lognormal_infeasibility(probs,quantiles,epsilon=.5):
    """Eliminate mu: all log-quantile slope intervals must intersect."""
    import mpmath as mp
    from fractions import Fraction as Q
    qmap={Q(str(p)):Q(str(q)) for p,q in zip(probs,quantiles)};eps=Q(str(epsilon));certificate=None
    if Q(1,2) in qmap:
        median=qmap[Q(1,2)];square=[(median-eps)**2,(median+eps)**2]
        for left in [Q(1,4),Q(1,10)]:
            if left not in qmap or 1-left not in qmap:continue
            product=[(qmap[left]-eps)*(qmap[1-left]-eps),(qmap[left]+eps)*(qmap[1-left]+eps)]
            if product[1]<square[0] or square[1]<product[0]:
                certificate=dict(probabilities=[str(left),str(1-left)],product_interval=list(map(str,product)),
                    median_square_interval=list(map(str,square)),argument='Lognormal Q(p)*Q(1-p)=Q(0.5)^2; disjoint rational intervals are impossible.')
                break
    with mp.workdps(80):
        z=[mp.sqrt(2)*mp.erfinv(2*mp.mpf(str(p))-1) for p in probs]
        lower=[mp.log(mp.mpf(str(q))-mp.mpf(str(epsilon))) for q in quantiles]
        upper=[mp.log(mp.mpf(str(q))+mp.mpf(str(epsilon))) for q in quantiles]
        intervals=[((lower[j]-upper[i])/(z[j]-z[i]),(upper[j]-lower[i])/(z[j]-z[i]),i,j)
                   for i in range(len(z)) for j in range(i+1,len(z))]
        lo=max(intervals,key=lambda t:t[0]);hi=min(intervals,key=lambda t:t[1]);gap=lo[0]-hi[1]
        return dict(proven_infeasible=certificate is not None,exact_rational_certificate=certificate,
            numerical_slope_contradiction=bool(gap>mp.mpf('1e-30')),
            sigma_lower=mp.nstr(lo[0],50),sigma_upper=mp.nstr(hi[1],50),gap=mp.nstr(gap,50),
            lower_pair=[lo[2],lo[3]],upper_pair=[hi[2],hi[3]],precision_decimal_digits=80,
            argument='All admissible lognormal sigmas must lie in every pairwise log-quantile slope interval; separated intervals are contradictory.')


def serialize(model):
    if model is None:return None
    if model.kind=='mixture':
        weights,parts=model.parameters;return dict(kind='mixture',weights=weights,components=[serialize(d) for d in parts])
    return dict(kind=model.kind,parameters=model.parameters,probabilities=model.probabilities,tails=model.tails)


def deserialize(record):
    if record is None:return None
    if record['kind']=='mixture':return Distribution('mixture',(record['weights'],[deserialize(d) for d in record['components']]))
    return Distribution(record['kind'],record['parameters'],record.get('probabilities'),tuple(record.get('tails',(1,2))))
