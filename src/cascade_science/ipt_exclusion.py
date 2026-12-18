"""Exclude every physically admissible solution of a two-bath SU(8) IPT closure.

A global proof for selected parameters. The bounds used here are deliberately
different from the local existence certificate in ipt_box. All decisions are
made on integers and rational numbers. Unresolved boxes are retained.
"""
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations
from math import comb

from .ipt_box import C, I, ONE, SCALE, ZERO, atomic_data, exp_interval, symmetric, triples
from .rational_bounds import pi_bounds


def overlap(x, y):
    return I(max(x.a, y.a), min(x.b, y.b))


def square(x):
    q = x*x
    return I(max(q.a, 0), q.b)


def inverse(z):
    scale = (square(z.re)+square(z.im)).inv()
    return C(z.re*scale, -z.im*scale)


def global_range(d, lo=Q(14, 25), hi=Q(163, 200), mlo=Q(-2), mhi=Q(3)):
    """The spectral first moment at a solution bounds n, then n0 bounds m."""
    if not (Q(1, 2) <= lo < hi < 1 and mlo < mhi):
        raise ValueError("Bad trial domain")
    # |Tr(Delta G)| <= ||v||/2, |Tr(SG)| <= 7 U/24 by the second equation.
    if sum(y*y for y in d.coupling) > 16**2:
        raise ValueError("Bound on the bath norm is insufficient")
    cap = 8+7*d.u/24+d.beta.inv()
    small, large = I.of(lo), I.of(hi)
    left = (d.mu-7*d.u*(small-ONE/2))*(1-small)-cap
    right = (7*d.u*(large-ONE/2)-d.mu)*large-cap
    below = small-triples(d, I.of(mlo))[0]
    above = triples(d, I.of(mhi))[0]-large
    if min(v.a for v in (left, right, below, above)) <= 0:
        raise ArithmeticError("First moment or Weiss endpoints did not close the domain")
    return dict(n=I.of(lo, hi), mt=I.of(mlo, mhi), left=left, right=right,
                below=below, above=above)


def mass_range(n, pair_relax=Q(0)):
    """Necessary physical interval. The lower envelope is concave in each sector."""
    a, b = n.fractions()
    if not Q(1, 2) <= a <= b < 1 or pair_relax < 0:
        raise ValueError("Invalid occupation or negative relaxation")

    def floor_mass(v):
        r = 8*v-int(8*v)
        return v*(1-v)+Q(3, 4)*r*(1-r)
    points = [a, b]+[Q(j, 8) for j in range(5, 8) if 8*a <= j <= 8*b]
    # x = 7(n+6D-7n²). Relaxing D>=Dmin by eps lowers x_min by 42 eps.
    return I.of(max(0, min(map(floor_mass, points))-42*pair_relax), 7*a*(1-a))


@lru_cache(maxsize=512)
def dominant_lines(data, s):
    """Exact thermal ratios relative to charge 6. No low-temperature truncation."""
    u = data.u
    prob = [comb(8, j)*exp_interval(-data.beta*(j-6)*(u*(j-2)/2-data.mu-s))
            for j in range(9)]
    total = sum(prob)
    p = [(prob[j]*(8-j)+prob[j+1]*(j+1))/(8*total) for j in range(8)]
    pairs = [(i, j, p[i]*p[j]*(j-i)**2) for i, j in combinations(range(8), 2)]
    variance = sum(row[2] for row in pairs)
    if variance.a <= 0:
        raise ArithmeticError("Unresolved variance of the reference atom")
    levels = [u*(2*i-7)/2-data.mu for i in range(8)]
    mean = levels[5]+u*sum((i-5)*a for i, a in enumerate(p))
    c = mean-levels[5]-levels[6]
    return levels, p, [(i, j, v/variance) for i, j, v in pairs], c


def shifted_atom(data, z, s):
    """A(z)-s after factoring out the two dominant poles, indices 5 and 6."""
    t, p, pairs, c = dominant_lines(data, s)
    u = data.u
    inv = [inverse(z+s-e) for e in t]
    rest = sum(p[i]*(i-5)*(i-6)*u*u*inv[i] for i in range(8))
    left = [(i-5)*u*a for i, a in enumerate(inv)]
    right = [(i-6)*u*a for i, a in enumerate(inv)]
    diff = sum(v*(left[i]+right[j]+left[i]*right[j]) for i, j, v in pairs)
    return (z+c+rest-s*diff)*inverse(1+diff)


def atom_union(data, z, pieces=96):
    """Enclose the continuum of reference shifts by a union, then a rectangle."""
    if type(pieces) is not int or pieces < 1:
        raise ValueError("Positive number of shift intervals required")
    a, b = data.shift.fractions()
    # The thermal weight of charge 5 varies fastest at the lower end.
    nodes = [a+(b-a)*Q(j, pieces)**3 for j in range(pieces+1)]
    vals = [shifted_atom(data, z, I.of(l, r)) for l, r in zip(nodes, nodes[1:])]
    return C(I(min(e.re.a for e in vals), max(e.re.b for e in vals)),
             I(min(e.im.a for e in vals), max(e.im.b for e in vals)))


@lru_cache(maxsize=12)
def grid(data, count):
    """Only the atomic factor, bath and thermal tail factors are independent of m."""
    if type(count) is not int or count < 1:
        raise ValueError("Positive integer cutoff required")
    family = data.shift.b-data.shift.a > SCALE//10**6
    if not family:
        poles, prob, pairs = atomic_data(data)
    pi = I.of(*pi_bounds())
    rows = []
    tail2 = data.beta/4
    for j in range(count):
        w = (2*j+1)*pi/data.beta
        z = C(ZERO, w)
        if family:
            atm = atom_union(data, z)
        else:
            y = [z*inverse(z-e) for e in poles]
            atm = (z*sum(p*t for p, t in zip(prob, y, strict=True))
                   *inverse(sum(v*y[i]*y[k] for i, k, v in pairs)))-data.shift
        delta = sum(I.of(v*v)*inverse(z-I.of(e))
                    for e, v in zip(data.energy, data.coupling, strict=True))
        rows.append((w, atm, z-delta))
        tail2 -= 2*ONE/(data.beta*w*w)
    if tail2.a <= 0:
        raise ArithmeticError("Tail sign not resolved")
    tail3 = square(data.beta)/(16*pi*pi*pi*square(I.of(Q(count)-Q(1, 2))))
    return rows, tail2, tail3


def normalized(raw, w):
    """Enclose P2(iw) by direct summation and its exact unit normalization."""
    re = direct = remainder = ZERO
    w2 = w*w
    for e, _, weight, _ in raw:
        e2 = square(e)
        q = weight/(w2+e2)
        re -= q*e
        direct += q
        remainder += q*e2
    im = -overlap(w*direct, (1-remainder)/w)
    return C(re, im)


class Slab:
    """One interval in m, with the x-dependence separated as a scalar."""
    def __init__(self, d, mt, n_domain, count):
        n, _, raw = triples(d, mt)
        self.n = overlap(n, n_domain)
        self.u = d.u
        self.factor = 2*d.beta.inv()
        a, b = self.n.fractions()
        self.q = I.of(b*(1-b), a*(1-a))
        self.h = d.mu-7*d.u*(self.n-ONE/2)
        self.variance = I.of(sum(v*v for v in d.coupling))
        points, self.tail2, self.tail3 = grid(d, count)
        self.rows = []
        for w, atm, base in points:
            r = inverse(normalized(raw, w))+atm-C(ZERO, w)-mt
            # Each reciprocal normalized resolvent has Im >= w (Cauchy-Schwarz).
            unit = inverse(C(r.re, I(max(w.a, r.im.a), r.im.b)))
            sx = d.u*d.u*unit
            level = base+self.h
            self.rows.append((level.re, level.im, sx.re, sx.im))

    def charge(self, x):
        val = ZERO
        for a, b, c, d in self.rows:
            re, im = a-x*c, b-x*d
            val += re/(square(re)+square(im))
        second = square(self.h)+self.variance+x*square(self.u)
        return ONE/2-self.n+self.factor*val+self.h*self.tail2+symmetric(second*self.tail3)

    def mass(self, x):
        val = ZERO
        for a, b, c, d in self.rows:
            re, im = a-x*c, b-x*d
            val += (re*c+im*d)/(square(re)+square(im))
        # |B(iw)G(iw)| <= 1/w^2. The exact omitted contribution needs no sign.
        err = symmetric(x*square(self.u)*self.tail2)
        return 7*self.q-x+(6*(self.factor*x*val+err))/self.u

    def exclude(self, depth=5, pair_relax=Q(0)):
        """Cover physical x by charge exclusions and monotonic mass exclusions."""
        limits = mass_range(self.n, pair_relax)
        cut = {}

        def at(t):
            if t not in cut:
                cut[t] = self.mass(I(t, t))
            return cut[t]

        def cover(a, b, left):
            # F2 decreases strictly with x; this test works on a whole strip.
            v = at(a)
            if v.b < 0:
                return [(a, b, "mass_upper", v)]
            err = self.charge(I(a, b))
            if err.a > 0 or err.b < 0:
                return [(a, b, "charge", err)]
            v = at(b)
            if v.a > 0:
                return [(a, b, "mass_lower", v)]
            mid = (a+b)//2
            if not left or mid in (a, b):
                return []
            first = cover(a, mid, left-1)
            if first:
                second = cover(mid, b, left-1)
                if second:
                    return first+second
            return []
        return cover(limits.a, limits.b, depth)


def exclusion(d, count=64, max_depth=12, mass_depth=5):
    """Adaptive complete bisection. Every leaf and every failed cell is returned."""
    domain = global_range(d)
    narrow = domain["n"]
    initial = domain["mt"]
    if not (0 <= max_depth <= 20 and 0 <= mass_depth <= 12):
        raise ValueError("Unreasonable bisection depth")
    results = []
    pending = [(initial, 0)]
    while pending:
        m, depth = pending.pop()
        entries = []
        reason = ""
        n = None
        try:
            n = triples(d, m)[0]
            if n.b < narrow.a or n.a > narrow.b:
                reason = "outside"
            else:
                s = Slab(d, m, narrow, count)
                n = s.n
                entries = s.exclude(mass_depth)
                if entries:
                    reason = "covered"
        except ArithmeticError:
            # Large slabs can temporarily include singular denominators.
            # They must be refined or explicitly remain undecided.
            pass
        if not reason and depth < max_depth:
            mid = (m.a+m.b)//2
            pending.extend([(I(mid, m.b), depth+1), (I(m.a, mid), depth+1)])
            continue
        results.append(dict(mt=m, n=n, depth=depth, reason=reason or "undecided", cells=entries))

    edge = initial.a
    for row in results:
        m = row["mt"]
        if m.a != edge or m.b <= m.a:
            raise ArithmeticError("Incomplete domain")
        edge = m.b
        if row["reason"] != "covered":
            continue
        span = mass_range(row["n"])
        cursor = span.a
        for a, b, method, v in row["cells"]:
            if a != cursor or b < a or not (
                    (method == "charge" and (v.b < 0 or v.a > 0)) or
                    (method == "mass_upper" and v.b < 0) or (method == "mass_lower" and v.a > 0)):
                raise ArithmeticError("Invalid interval witness")
            cursor = b
        if cursor != span.b:
            raise ArithmeticError("Incomplete physical mass range")
    if edge != initial.b:
        raise ArithmeticError("Incomplete Weiss range")
    return domain, results, all(r["reason"] != "undecided" for r in results)
