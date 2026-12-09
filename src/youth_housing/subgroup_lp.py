"""Finite-partition weak-quantile mixture LPs with exact endpoint ordering.

Numerical HiGHS optima are checked against rational dual bounds and, when
recoverable from the numerical support, rational feasible primal witnesses.
"""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction as Q

import numpy as np
from scipy.optimize import linprog


def rational(x):
    return x if isinstance(x, Q) else Q(str(x))


def quantiles(values):
    result = tuple((rational(p), rational(l), rational(u)) for p, l, u in values)
    if any(not (0 < p < 1 and l <= u) for p, l, u in result):
        raise ValueError('Invalid weak-quantile restriction')
    return result


def partition(endpoints, positive_support=True):
    """Integer ranks identify alternating open intervals and singleton cells."""
    points = sorted(set(map(rational, endpoints)) | ({Q(0)} if positive_support else set()))
    index = {x: 2*i+1 for i, x in enumerate(points)}
    cells = np.arange(2*len(points)+1)
    if positive_support:
        cells = cells[cells > index[Q(0)]]
    return points, index, cells


def count_weight_bounds(male, female, total, half_unit):
    """Project a coherent rounded-count polytope to the female mixture weight.

    Count intervals are closed conservative rounding envelopes, in thousands.
    Impose M+F=T jointly, rather than independently perturbing ratios.
    """
    m, f, t, h = map(rational, (male, female, total, half_unit))
    if h < 0 or min(m-h, f-h, t-h) <= 0:
        raise ValueError('Invalid count rounding domain')
    ml, mu, fl, fu, tl, tu = m-h, m+h, f-h, f+h, t-h, t+h
    candidates = [(x, y) for x in (ml, mu) for y in (fl, fu)]
    candidates += [(x, z-x) for x in (ml, mu) for z in (tl, tu)]
    candidates += [(z-y, y) for y in (fl, fu) for z in (tl, tu)]
    vertices = [(x, y) for x, y in candidates if ml <= x <= mu and fl <= y <= fu and tl <= x+y <= tu]
    if not vertices:
        raise ValueError('Incompatible published count intervals')
    ratios = [y/(x+y) for x, y in vertices]
    lo, hi = min(ratios), max(ratios)
    return ((1-hi, 1-lo), (lo, hi)), vertices


def _dot(row, x):
    return sum((a*b for a, b in zip(row, x) if a and b), Q(0))


def primal_witness(A, b, values):
    """Recover a rational basic witness on the solver's nonzero support."""
    support = np.flatnonzero(values > 1e-12)
    if not len(support):
        return None
    rows = [([Q(1)]*len(support), Q(1))]
    slacks = [float(rhs)-sum(float(row[j])*values[j] for j in support) for row, rhs in zip(A, b)]
    rows += [([A[i][j] for j in support], b[i]) for i in sorted(range(len(A)), key=lambda i: abs(slacks[i])) if abs(slacks[i]) < 1e-8]
    basis = {}
    for row, rhs in rows:
        row = list(row)+[rhs]
        for pivot in sorted(basis):
            if row[pivot]:
                scale = row[pivot]
                row = [a-scale*v for a, v in zip(row, basis[pivot])]
        pivot = next((i for i, v in enumerate(row[:-1]) if v), None)
        if pivot is None:
            continue
        scale = row[pivot]
        basis[pivot] = [v/scale for v in row]
        if len(basis) == len(support):
            break
    if len(basis) != len(support):
        return None
    answer = [Q(0)]*len(support)
    for pivot in sorted(basis, reverse=True):
        row = basis[pivot]
        answer[pivot] = row[-1]-sum(row[j]*answer[j] for j in range(pivot+1, len(answer)))
    x = [Q(0)]*len(values)
    for j, v in zip(support, answer):
        x[j] = v
    if min(x) < 0 or sum(x) != 1 or any(_dot(row, x) > rhs for row, rhs in zip(A, b)):
        return None
    return x


@dataclass
class Optimum:
    value: float
    dual_bound: Q
    witness_value: Q | None
    primal_violation: float

    @property
    def exact(self):
        return self.witness_value if self.witness_value == self.dual_bound else None


class QuantileMixture:
    def __init__(self, aggregate, groups, weights, positive_support=True):
        self.aggregate = quantiles(aggregate)
        self.groups = tuple(quantiles(g) for g in groups)
        self.weights = tuple(tuple(map(rational, w)) for w in weights)
        self.positive_support = positive_support
        if not self.groups or len(self.groups) != len(self.weights):
            raise ValueError('Group/weight mismatch')
        if any(not (0 <= l <= u <= 1) for l, u in self.weights):
            raise ValueError('Invalid mixture weight interval')
        self.endpoints = sorted({x for q in (self.aggregate, *self.groups) for _, l, u in q for x in (l, u)})
        self.cache = {}
        self.solves = 0
        self.max_primal_violation = 0.
        self.max_certificate_gap = 0.
        self.unresolved_signs = 0
        A, b, _ = self._compile([])
        result = self._solve_raw(np.zeros(len(A[0])), A, b)
        self.compatible = result.status == 0
        self.compatibility_status = int(result.status)
        self.compatibility_message = result.message
        self.compatibility_witness = primal_witness(A, b, result.x) if self.compatible else None
        if result.status not in [0, 2]:
            raise RuntimeError('Compatibility LP did not resolve: '+result.message)

    def _compile(self, thresholds):
        _, index, cells = partition([*self.endpoints, *thresholds], self.positive_support)
        n, k = len(cells), len(self.groups)
        A, b = [], []
        def append(row, rhs):
            A.append(tuple(row)); b.append(rational(rhs))
        for g, (lo, hi) in enumerate(self.weights):
            row = [Q(int(i//n == g)) for i in range(k*n)]
            append(row, hi); append([-x for x in row], -lo)
        for j, qs in enumerate((self.aggregate, *self.groups)):
            for p, l, u in qs:
                below = [Q(int(cell < index[l]))-p for cell in cells]
                upto = [p-Q(int(cell <= index[u])) for cell in cells]
                append([below[i % n] if j == 0 or i//n == j-1 else Q(0) for i in range(k*n)], 0)
                append([upto[i % n] if j == 0 or i//n == j-1 else Q(0) for i in range(k*n)], 0)
        return A, b, (index, cells, k)

    def _solve_raw(self, c, A, b):
        self.solves += 1
        return linprog(c, A_ub=np.asarray(A, dtype=float), b_ub=np.asarray(b, dtype=float),
                       A_eq=np.ones((1, len(c))), b_eq=[1.], bounds=(0, None), method='highs-ds',
                       options={'primal_feasibility_tolerance':1e-10, 'dual_feasibility_tolerance':1e-10})

    def _optimize(self, c, A, b):
        result = self._solve_raw(c, A, b)
        if not result.success:
            raise RuntimeError('Feasible information set failed objective LP: '+result.message)
        y = [min(Q(0), Q(float(v)).limit_denominator(10**7)) for v in result.ineqlin.marginals]
        active = [(row, yi) for row, yi in zip(A, y) if yi]
        residual = [rational(int(ci))-sum((row[j]*yi for row, yi in active if row[j]), Q(0)) for j, ci in enumerate(c)]
        dual = _dot(b, y)+min(residual)
        witness = primal_witness(A, b, result.x)
        witness_value = None if witness is None else _dot([Q(int(v)) for v in c], witness)
        violation = max(0., float(np.max(np.asarray(A, dtype=float)@result.x-np.asarray(b, dtype=float))),
                        abs(float(result.x.sum())-1), -float(result.x.min()))
        if violation > 2e-9:
            raise ArithmeticError('LP primal residual exceeds verification tolerance')
        gap = abs(float(result.fun)-float(dual))
        if gap > 2e-8:
            raise ArithmeticError('Rational dual certificate differs from numerical optimum')
        if witness_value is not None and abs(float(witness_value)-float(result.fun)) > 2e-8:
            raise ArithmeticError('Rational primal witness differs from numerical optimum')
        self.max_primal_violation = max(self.max_primal_violation, violation)
        self.max_certificate_gap = max(self.max_certificate_gap, gap)
        return Optimum(float(result.fun), dual, witness_value, violation)

    def gain(self, s, a):
        """Bounds for P(Y>=s)-P(Y>=a)=P(Y<a)-P(Y<s)."""
        if not self.compatible:
            raise ValueError('Incompatible information set; restrictions were not relaxed')
        s, a = map(rational, (s, a))
        def rank(x):
            return bisect_left(self.endpoints, x), bisect_right(self.endpoints, x), (x > 0)-(x < 0)
        signature = rank(s), rank(a), (s > a)-(s < a)
        if signature not in self.cache:
            A, b, (index, cells, k) = self._compile([s, a])
            c = np.tile((cells < index[a]).astype(int)-(cells < index[s]).astype(int), k)
            lo, neg_hi = self._optimize(c, A, b), self._optimize(-c, A, b)
            positive = lo.dual_bound > 0
            nonpositive = lo.witness_value is not None and lo.witness_value <= 0
            sign = 'positive' if positive else 'nonpositive' if nonpositive else 'unresolved_numerical'
            if sign == 'unresolved_numerical':self.unresolved_signs += 1
            self.cache[signature] = dict(lo=lo.value, hi=-neg_hi.value,
                lo_exact=str(lo.exact) if lo.exact is not None else '',
                hi_exact=str(-neg_hi.exact) if neg_hi.exact is not None else '',
                lower_certificate=str(lo.dual_bound), lower_feasible_witness='' if lo.witness_value is None else str(lo.witness_value),
                sign=sign)
        return self.cache[signature]
