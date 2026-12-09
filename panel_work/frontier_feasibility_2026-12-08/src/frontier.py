"""Exact threshold-cell inverses with a linked, uncertain baseline cost."""
from fractions import Fraction as Q
from bisect import bisect_left,bisect_right
from dataclasses import dataclass
from common import *
from youth_housing.subgroup_lp import QuantileMixture,rational as F

@dataclass(frozen=True)
class Cell:
    lo:Q
    hi:Q|None
    point:bool=False
    def representative(self):
        if self.point:return self.lo
        return (self.lo+self.hi)/2 if self.hi is not None else self.lo+1

def cells(endpoints):
    out=[Cell(Q(0),Q(0),True)];last=Q(0)
    for e in endpoints:out.extend([Cell(last,e),Cell(e,e,True)]);last=e
    out.append(Cell(last,None))
    return out

class Kernel:
    def __init__(self,name,engine,aggregate_formula=False):
        self.name=name;self.engine=engine;self.e=engine.endpoints;self.cells=cells(self.e);self.bounds={};self.aggregate_formula=aggregate_formula
        if not engine.compatible:raise ValueError('Incompatible earnings restrictions; no relaxation')
    def index(self,x):
        x=F(x)
        if x<0:raise ValueError('Nonnegative earnings thresholds required')
        if x==0:return 0
        j=bisect_left(self.e,x)
        return 2*j+2 if j<len(self.e) and self.e[j]==x else 2*j+1
    def analytic(self,s,a):
        qs=self.engine.aggregate
        low=lambda x:max([Q(0)]+[p for p,l,u in qs if u<x])
        high=lambda x:Q(0) if x<=0 else min([Q(1)]+[p for p,l,u in qs if l>=x])
        return max(Q(0),low(a)-high(s)),high(a)-low(s)
    def build(self):
        path=BASE/f'data/kernel_{self.name}.json'
        signature=dict(aggregate=[[str(v) for v in q] for q in self.engine.aggregate],
            groups=[[[str(v) for v in q] for q in group] for group in self.engine.groups],
            weights=[[str(v) for v in w] for w in self.engine.weights],lp_sha256=sha(ROOT/'src/youth_housing/subgroup_lp.py'))
        cached=json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
        if cached and cached['inputs']!=signature:raise ValueError('Kernel cache input mismatch; no silent replacement')
        if cached:self.bounds={(r['s_cell'],r['a_cell']):(Q(r['lower_exact']),Q(r['upper_exact'])) for r in cached['bounds']}
        for i,ac in enumerate(self.cells):
            for j,sc in enumerate(self.cells[:i+1]):
                if i==j and ac.point:continue
                if (j,i) in self.bounds:continue
                s,a=sc.representative(),ac.representative()
                if i==j:
                    s=ac.lo+(ac.hi-ac.lo)/3 if ac.hi is not None else ac.lo+1
                    a=ac.lo+2*(ac.hi-ac.lo)/3 if ac.hi is not None else ac.lo+2
                found=self.engine.gain(s,a)
                if not found['lo_exact'] or not found['hi_exact']:raise ArithmeticError('Uncertified LP endpoint')
                lo,hi=Q(found['lo_exact']),Q(found['hi_exact'])
                if self.aggregate_formula:
                    assert (lo,hi)==self.analytic(s,a),(s,a,lo,hi,self.analytic(s,a))
                assert 0<=lo<=hi<=1
                self.bounds[j,i]=(lo,hi)
        if not cached:js(f'data/kernel_{self.name}.json',dict(inputs=signature,bounds=[dict(s_cell=j,a_cell=i,lower_exact=str(v[0]),upper_exact=str(v[1])) for (j,i),v in self.bounds.items()]))
        self.levels=[sorted({v[k] for v in self.bounds.values() if v[k]>0}) for k in [0,1]]
        self.best={}
        for kind in [0,1]:
            for i in range(len(self.cells)):
                for g in self.levels[kind]:
                    eligible=[j for j in range(i+1) if (j,i) in self.bounds and self.bounds[j,i][kind]>=g]
                    self.best[kind,i,g]=max(eligible,default=None)
        return self
    def gain(self,s,a):
        s,a=F(s),F(a)
        if s==a:return Q(0),Q(0)
        if s>a:
            lo,hi=self.gain(a,s);return -hi,-lo
        return self.bounds[self.index(s),self.index(a)]
    def shared_cap(self,a,g,kind):
        i=self.index(a)
        lev=next((v for v in self.levels[kind] if v>=g),None)
        if lev is None:return None
        j=self.best[kind,i,lev]
        if j is None:return None
        sc=self.cells[j]
        cap=min(a,sc.hi) if sc.hi is not None else a
        # A strictly positive gain always needs s<a, even inside one open cell.
        attained=cap<a and sc.point
        return cap,attained
    def inverse(self,AL,AU,tau,g,kind):
        """Minimum fixed savings d; kind0 guarantees, kind1 possibility; g>0."""
        AL,AU,tau,g=map(F,(AL,AU,tau,g))
        if not (0<AL<=AU and tau>0 and 0<g<=1):raise ValueError('Invalid frontier domain')
        alpha,beta=AL/tau,AU/tau;D=AL
        if kind==0:
            candidates=sorted({alpha,beta,*[e for e in self.e if alpha<=e<=beta]})
            needed=[]
            for a in candidates:
                cap=self.shared_cap(a,g,0)
                if cap is None:return None,False
                needed.append(((a-cap[0])*tau,cap[1]))
            d=max(v for v,att in needed)
            attained=all(att for v,att in needed if v==d)
            return (d,attained) if d<D or (d==D and attained) else (None,False)
        needed=[]
        for i,ac in enumerate(self.cells):
            if ac.hi is not None and ac.hi<alpha or ac.lo>beta:continue
            lo=max(alpha,ac.lo);hi=min(beta,ac.hi) if ac.hi is not None else beta
            lo_closed=(ac.point or lo>ac.lo);hi_closed=(ac.point or ac.hi is None or hi<ac.hi)
            if lo==alpha and (ac.point or alpha>ac.lo):lo_closed=True
            if hi==beta and (ac.point or ac.hi is None or beta<ac.hi):hi_closed=True
            if lo>hi or (lo==hi and not(lo_closed and hi_closed)):continue
            lev=next((v for v in self.levels[1] if v>=g),None)
            j=self.best.get((1,i,lev)) if lev is not None else None
            if j is None:continue
            sc=self.cells[j]
            top=sc.hi
            d=Q(0) if top is None or top>=lo else (lo-top)*tau
            attained=d>0 and lo_closed and sc.point
            # A zero baseline point cannot support positive gain; all other overlaps
            # admit positive differences approaching the zero infimum.
            if d<D or d==D and attained:needed.append((d,attained))
        if not needed:return None,False
        d=min(v for v,att in needed)
        return d,any(att for v,att in needed if v==d)
    def inverse_steps(self,AL,AU,tau,kind):
        rows=[];previous=Q(0)
        for g in self.levels[kind]:
            d,att=self.inverse(AL,AU,tau,g,kind)
            if rows and rows[-1]['d']==d and rows[-1]['attained']==att:rows[-1]['g_hi']=g
            else:rows.append(dict(g_lo=previous,g_hi=g,d=d,attained=att))
            previous=g
        if previous<1:rows.append(dict(g_lo=previous,g_hi=Q(1),d=None,attained=False))
        return rows

def at_saving(inverse,d):
    return max([Q(0)]+[r['g_hi'] for r in inverse if r['d'] is not None and (d>r['d'] or d==r['d'] and r['attained'])])

def direct_steps(low,high,D):
    knots=sorted({Q(0),D,*[r['d'] for r in low+high if r['d'] is not None]})
    out=[]
    for i,k in enumerate(knots):
        out.append(dict(cell='point',left=k,right=k,at=k,lower=at_saving(low,k),upper=at_saving(high,k)))
        if i+1<len(knots):
            nxt=knots[i+1];at=(k+nxt)/2
            out.append(dict(cell='open',left=k,right=nxt,at=at,lower=at_saving(low,at),upper=at_saving(high,at)))
    return out

def linked_direct_independent(kernel,AL,AU,tau,d):
    """Independent exact two-dimensional breakpoint enumeration for regression checks."""
    AL,AU,tau,d=map(F,(AL,AU,tau,d))
    if not 0<=d<=AL:raise ValueError('Savings outside common nonnegative-cost domain')
    knots=sorted({AL,AU,*[tau*e for e in kernel.e if AL<=tau*e<=AU],*[d+tau*e for e in kernel.e if AL<=d+tau*e<=AU]})
    checks=knots+[(a+b)/2 for a,b in zip(knots,knots[1:])]
    values=[kernel.gain((A-d)/tau,A/tau) for A in checks]
    return min(v[0] for v in values),max(v[1] for v in values)
