"""Upper bounds on the self-energy second moment and an independent projection check."""
from fractions import Fraction as Q
from itertools import combinations, product

from .charge_moments import Incompatible, lagrange
from .ipt_box import I, ONE, ZERO
from .ipt_exclusion import square
from .thermal_polynomial import sqrt_bound


def fourth_charge(raw):
    """Upper hull of (M-4)^4 given the moments through degree three."""
    first, second, third = raw
    # (16-q^2)(q-k)(q-k-1) >= 0, q=-4,...,4.
    return min(((2*k+1)*third+(16-k*(k+1))*second-16*(2*k+1)*first+16*k*(k+1)
                for k in range(-4, 4)), key=lambda v: v.b)


def upper_second(p, skew, *, chain=False):
    """Return an upper bound; only its upper endpoint is used.

    The optional chain inequality applies to thermal states with independent
    scalar baths and a density interaction. It uses the nonpositive sign of
    projected hopping and <Y²> <= <T²> in the basis of open chains.
    """
    t, v, _, m2, _ = p.raw
    h = 7*(p.n-ONE/2)
    e = p.u*h-p.mu
    fourth = ONE/16+11*m2/8+fourth_charge(p.raw[2:])/2-4*h*skew-6*square(h)*p.mass-square(square(h))
    onsite = ((square(e)+p.cap)*p.mass+2*p.u*e*skew
              +square(p.u)*(fourth-square(p.mass)))
    # <(Z-h)^2 T_a> <= sqrt(A) C.
    cross = 4*p.u*sqrt_bound(p.cap)*p.mass+(6*p.u*h-2*p.mu)*v-p.u*(4*square(h)+7)*t
    current = 3*(20-m2)*p.cap-40*square(t)
    if chain:
        current = min(current, (20-m2)*p.cap*7/4, key=lambda x: x.b)
        if t.a > 0:
            raise Incompatible("Hopping sign")
        if t.b < 0:
            directed = 4*p.u*(square(v)/t-7*t/4)-2*(p.mu+p.u*h)*v
            cross = min(cross, directed, key=lambda x: x.b)
    u = onsite+cross+current
    if u.b < 0:
        raise Incompatible("Negative upper bound for the second moment")
    return I(0, u.b)


def residual(p, cap, first, indices):
    """Cauchy inequality on the unmeasured fraction of the self-energy spectrum."""
    if (not 1 <= len(indices) <= 3 or len(set(indices)) != len(indices)
            or any(type(i) is not int or not 0 <= i < len(p.data) for i in indices)):
        raise ValueError("Expected one to three different node indices")
    points = [p.data[i] for i in indices]
    weight = moment = second = ZERO
    for c, item in zip(lagrange(points), points, strict=True):
        w, z = item.w, item.sigma
        weight -= c*w*z.im
        moment -= c*square(w)*z.re
        second += c*square(w)*(p.mass+w*z.im)
    if weight.a > p.mass.b or second.a > cap.b:
        raise Incompatible("Fractional mass or second moment")
    remainder = I(0, p.mass.b-max(weight.a, 0))
    remaining_second = I(0, cap.b-max(second.a, 0))
    return square(first-moment)-remainder*remaining_second


def best_residual(p, cap, first):
    options = (idx for n in (1, 2, 3) for idx in combinations(range(len(p.data)), n))
    return max(((residual(p, cap, first, i).a, i) for i in options))


def configurations():
    """Enumerate all eight-component occupations, without a binomial formula."""
    rows = [[] for _ in range(9)]
    for occ in product((0, 1), repeat=8):
        rows[sum(occ)].append((sum(occ[1:]), sum(occ[2:]), occ[0]))
    return tuple(map(tuple, rows))


OCC = configurations()


def reverse_pivots(p, i, trial, shift=Q(0), *, alpha=1):
    """Second implementation after the common trace bounds. Uses exact fractions.

    Enumerate the local configurations. Build conditional means and bond
    strengths from counts. Eliminate the last row first. Positive residual
    pivots are sufficient for exclusion at the supplied eigenvalue shift.
    """
    if (len(trial) != 13 or any(type(t) is not int or abs(t) > 1 << 54 for t in trial)
            or type(i) is not int or not 0 <= i < len(p.data)
            or type(alpha) is not int or not 1 <= alpha <= 256):
        raise ValueError("Invalid projection")
    a = [Q(t, 1 << 20) for t in trial[:8]]
    lam, lin, x, y, z = multipliers = [Q(t, 1 << 20) for t in trial[8:]]
    cap = p.cap.fractions()[1]
    node = p.data[i]
    w, high = node.w.fractions()
    measured = max(h*h*(p.mass.fractions()[1]+g*node.composite.im.fractions()[1])
                   for h, g in product((w, high), repeat=2))
    constant = sum(min(t*edge for edge in v.fractions())
                   for t, v in zip(multipliers, p.raw, strict=True))-measured-Q(shift)
    diff = [a[j+1]-a[j] for j in range(7)]
    base = []
    edges = []
    for j in range(8):
        centered = Q(2*j-7, 2)
        potentials = [centered*u-mu for u, mu in product(p.u.fractions(), p.mu.fractions())]
        cross = min(2*(j-7*n)*v*a[j] for n, v in product(p.n.fractions(), potentials))
        cost = 1+(1+alpha)*(cap+max(b*b for b in potentials))/(w*w)
        base.append(cross-cost*a[j]*a[j])
        # Twice h_j directly from the list of seven occupations.
        spectators = (1,)*j+(0,)*(7-j)
        twice = sum(diff[j-1] if b else -diff[j] for b in spectators)
        n0 = sum(q == j and not na for q, _, na in OCC[j])
        n1 = sum(q == j and na for q, _, na in OCC[j+1])
        edges.append(cap*(twice-lam-lin*centered)**2*Q(n0*n1, len(OCC[j])*len(OCC[j+1])))
    penalty = [49*(1+Q(1, alpha))*cap*t*t/(w*w) for t in diff]
    diag = []
    for m, rows in enumerate(OCC):
        q = m-4
        part = sum(base[j]-penalty[r] for j, r, _ in rows)/len(rows)
        diag.append(constant+part-x*q-y*q*q-z*q**3)
    pivots = [diag[-1]]
    for j in range(7, -1, -1):
        if pivots[-1] <= 0:
            break
        pivots.append(diag[j]-edges[j]/pivots[-1])
    return pivots
