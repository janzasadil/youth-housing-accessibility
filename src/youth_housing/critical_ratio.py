"""Closed-interval quantile LP bounds and symmetric log-rent robustness.

This composes the preserved subgroup LP; it does not change its constraints.
"""
from bisect import bisect_left
from fractions import Fraction as Q
import math

import numpy as np

from .subgroup_lp import rational as F


class CriticalRatio:
    def __init__(self, engine):
        if not engine.compatible:
            raise ValueError('Incompatible earnings information; no relaxation allowed')
        self.engine=engine
        self.endpoints=sorted(set(engine.endpoints))
        if not self.endpoints or min(self.endpoints)<=0:
            raise ValueError('Critical ratios require strictly positive quantile endpoints')
        self.A,self.b,(self.index,self.cells,self.k)=engine._compile([])
        self.intervals={}
        self.positive=[]
        self.ratio=None

    def evaluate(self):
        """All ordered endpoint pairs u<=v, including singleton intervals."""
        for i,u in enumerate(self.endpoints):
            for j in range(i,len(self.endpoints)):
                v=self.endpoints[j]
                c=np.tile(((self.cells>=self.index[u])&(self.cells<=self.index[v])).astype(int),self.k)
                optimum=self.engine._optimize(c,self.A,self.b)
                if optimum.exact is None:
                    raise ArithmeticError('Closed-interval optimum lacks matching rational certificates')
                probability=optimum.exact
                record=dict(i=i,j=j,left_exact=str(u),right_exact=str(v),singleton=i==j,
                    endpoint_ratio=float(v/u),endpoint_ratio_exact=str(v/u),
                    lower_probability=float(probability),lower_probability_exact=str(probability),
                    rational_dual_bound=str(optimum.dual_bound),rational_primal_value=str(optimum.witness_value),
                    certified_positive=probability>0)
                self.intervals[i,j]=record
                if probability>0:self.positive.append((u,v,probability))
        self.ratio=min((v/u for u,v,p in self.positive),default=None)
        return list(self.intervals.values())

    def core(self,s,a):
        """Largest closed endpoint interval contained in the half-open gain set."""
        s,a=F(s),F(a)
        i=bisect_left(self.endpoints,s)
        j=bisect_left(self.endpoints,a)-1
        return self.intervals.get((i,j)) if i<=j else None

    def positive_gain(self,s,a):
        core=self.core(s,a)
        return bool(core is not None and core['certified_positive'])

    def global_robustness(self,alone,shared):
        k=F(alone)/F(shared)
        if self.ratio is None:
            return dict(positive_any_tau=False,identification_margin=None,
                adverse_global_radius=0.,adverse_global_attained=True,
                favourable_restore_infimum=None,favourable_restore_attained=False,
                status_of_restoration='no finite positive-probability endpoint interval')
        comparison=k/self.ratio
        positive=comparison>1
        margin=math.log(float(comparison))
        return dict(cost_ratio=float(k),cost_ratio_exact=str(k),margin_ratio_exact=str(comparison),
            identification_margin=margin,positive_any_tau=positive,
            adverse_global_radius=margin/2 if positive else 0.,
            adverse_global_squared_multiplier_exact=str(comparison if positive else Q(1)),
            adverse_global_attained=True,
            favourable_restore_infimum=None if positive else -margin/2,
            favourable_restore_squared_multiplier_exact='' if positive else str(1/comparison),
            favourable_restore_attained=False,
            status_of_restoration='already positive; restoration not required' if positive else 'infimum only; strictly larger radius required')

    def fixed_threshold(self,alone,shared,tau):
        a,s=F(alone)/F(tau),F(shared)/F(tau)
        baseline=self.engine.gain(s,a)
        positive=self.positive_gain(s,a)
        if (baseline['sign']=='positive')!=positive or baseline['sign']=='unresolved_numerical':
            raise AssertionError('Closed-interval criterion and original LP disagree at fixed threshold')
        if not positive:
            return dict(initially_positive=False,adverse_radius_infimum=0.,adverse_minimum_attained=True,
                critical_multiplier_exact='1',positive_at_critical_radius=False,
                baseline_lower_exact=baseline['lo_exact'],boundary_lower_exact=baseline['lo_exact'],
                boundary_dual_bound=baseline['lower_certificate'],boundary_primal_value=baseline['lower_feasible_witness'],
                strict_left_neighborhood_exists=False,before_positive=None,after_positive=False,
                attainment_reason='already nonpositive at radius zero')
        capacity=[(min(u/s,a/v),u/s<a/v,u,v) for u,v,p in self.positive]
        cap=max(x[0] for x in capacity)
        positive_at_boundary=any(h==cap and closed for h,closed,u,v in capacity)
        at=self.engine.gain(s*cap,a/cap)
        if self.positive_gain(s*cap,a/cap)!=positive_at_boundary or (at['sign']=='positive')!=positive_at_boundary:
            raise AssertionError('Fixed-threshold boundary convention failed')
        breaks=sorted({u/s for u in self.endpoints if u/s>=1}|{a/v for v in self.endpoints if a/v>=1}|{Q(1),cap})
        previous=max((x for x in breaks if x<cap),default=Q(1))
        following=min((x for x in breaks if x>cap),default=2*cap)
        after=(following+cap)/2
        after_result=self.engine.gain(s*after,a/after)
        assert after_result['sign']=='nonpositive'
        if cap>1:
            before=(previous+cap)/2
            before_result=self.engine.gain(s*before,a/before)
            assert before_result['sign']=='positive'
        else:before=None
        return dict(initially_positive=True,adverse_radius_infimum=math.log(float(cap)),
            adverse_minimum_attained=not positive_at_boundary,critical_multiplier_exact=str(cap),
            positive_at_critical_radius=positive_at_boundary,baseline_lower_exact=baseline['lo_exact'],
            boundary_lower_exact=at['lo_exact'],boundary_dual_bound=at['lower_certificate'],
            boundary_primal_value=at['lower_feasible_witness'],before_multiplier_exact='' if before is None else str(before),
            after_multiplier_exact=str(after),strict_left_neighborhood_exists=cap>1,
            before_positive=True if cap>1 else None,after_positive=False,
            attainment_reason='upper earnings threshold hits an included interval endpoint; exclusion is immediate' if not positive_at_boundary else
                'lower earnings threshold hits an endpoint that remains included; elimination requires a strictly larger radius')
