"""All-frequency, all-branch particle-hole certificate for symmetric THF + IPT.

Positive numbers only on the final comparison. No numerical root or
state of a simulator is an input. See docs/science/ipt_neutrality_ru.md.
"""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from math import comb, factorial, isqrt

from .hexagon_bounds import PI
from .ipt_box import I, ONE, SCALE, ZERO, exp_interval
from .ipt_exclusion import square
from .mesh_bounds import orbits


PARAMETERS = ("theta", "gamma", "m", "velocity", "prime", "lam")
TOL = Q("1e-9")
UNIT = 1 << 22


def root(x):
    if x.a < 0:
        raise ArithmeticError("Negative radicand")
    return I(isqrt(SCALE*x.a), isqrt(SCALE*x.b)+1)


def upper(x):
    return I(x.b, x.b)


def lower(x):
    return I(x.a, x.a)


def geometry(row):
    """Intervals include both the decimal specification and rounded parameter files."""
    pars = {k: I.of(Q(row[k])-TOL, Q(row[k])+TOL) for k in PARAMETERS}
    a = PI*pars["theta"]/360
    if not 0 < a.a <= a.b < SCALE//20:
        raise ValueError("Angle outside the small-angle enclosure")
    # sin(a) through the cubic and quintic partial sums.
    radius = I.of("3.406")*(a-a*square(a)/6+I(0, (a*square(square(a))/120).b))
    return dict(v2=square(radius*pars["velocity"]), p2=square(radius*pars["prime"]),
                m2=square(pars["m"]), gamma2=square(pars["gamma"]),
                exponent=square(pars["lam"]*4*PI/3))


def arc(x):
    """atan x on [0, 1/sqrt(3)] by adjacent partial sums."""
    if not 0 <= x.a <= x.b <= 3*SCALE//5:
        raise ValueError("Unexpected coordinate")
    t = square(x)
    y = ZERO
    for n in reversed(range(56)):
        y = ONE/(2*n+1)-t*y
    rest = ONE
    for _ in range(56):
        rest *= t
    return x*(y+I(0, (rest/113).b))


@lru_cache(maxsize=16)
def radii(length, parts):
    """Enclose x=|k/R|² on disjoint rings with rigorously bounded area."""
    if length:
        table = defaultdict(Q)
        for x, _, wt in orbits(length):
            table[x] += wt
        return tuple((x, I.of(x), I.of(w)) for x, w in sorted(table.items()))
    if type(parts) is not int or not 8 <= parts <= 8192:
        raise ValueError("Choose 8–8192 radial pieces")
    a = root(I.of(3))/2
    area = 3*a
    previous = ZERO
    edge = Q(0)
    result = []
    for outer, size in ((False, parts), (True, parts//4)):
        for j in range(1, size+1):
            t = Q(j, size)
            hi = (3+t*t)/4 if outer else 3*t*t/4
            x = I.of(hi)
            piece = x*PI
            if outer:
                piece -= 6*(x*arc(I.of(t)/(2*a))-a*I.of(t)/2)
            cdf = ONE if hi == 1 else piece/area
            width = cdf-previous
            if width.a <= 0 or hi <= edge:
                raise ArithmeticError("Invalid area")
            result.append(((edge+hi)/2, I.of(edge, hi), width))
            previous, edge = cdf, hi
    return tuple(result)


def cutoff(t):
    """exp(-t) on [0, 4] by the alternating series after division by 16."""
    if not 0 <= t.a <= t.b <= 4*SCALE:
        raise ValueError("Cutoff exponent outside the enclosure")
    x = t/16
    p = ONE
    for j in range(17, 0, -1):
        p = 1-x*p/j
    p += I.of(0, Q(1, 4**18*factorial(18)))
    for _ in range(4):
        p = square(p)
    return p


@dataclass(frozen=True)
class Material:
    mass: I
    splitting2: I
    rings: tuple
    groups: tuple


def material(row, length, parts=384, bins=12):
    p = geometry(row)
    rings, groups = [], {}
    for mid, x, wt in radii(length, parts):
        f = cutoff(x*p["exponent"])
        v = p["p2"]*x
        a = f*(p["gamma2"]+v)
        # L is a squared matrix singular value. Store E L, E L D, E L².
        a2 = square(a)+4*square(f)*p["gamma2"]*v
        dispersion = p["v2"]*x
        weight = a*wt
        if min(dispersion.a, weight.a, a2.a) < 0:
            raise ValueError("Require nonnegative weights")
        rings.append((dispersion.a, weight.b))
        idx = min(bins-1, int(bins*mid))
        old = groups.get(idx, (ZERO, ZERO, ZERO))
        groups[idx] = (old[0]+weight, old[1]+dispersion*weight, old[2]+a2*wt)
    if not groups or any(y[0].a <= 0 for y in groups.values()):
        raise ArithmeticError("Empty group")
    return Material(sum(g[0] for g in groups.values()), p["m2"], tuple(rings), tuple(groups.values()))


def d_upper(mat, omega, gamma):
    """d=−Im Δ at any positive imaginary frequency, 0 ≤ Γ ≤ gamma."""
    if omega.a <= 0 or gamma.a < 0:
        raise ValueError("Require positive frequency and nonnegative damping")
    left, right = lower(omega), upper(omega+gamma)
    # The minimum of c/(c²+M²) is at one endpoint of the c interval.
    slope = min((c/(square(c)+mat.splitting2)).a for c in (left, right))
    val = 0
    for d, weight in mat.rings:
        val += weight*SCALE//(omega.a+d*slope//SCALE)+1
    return I(val, val)


def atomic_upper(beta, u):
    """U² Var(X²)/E X² in the PH atom, using Var(X²) ≤ E[(X²−1/4)²]."""
    total, raw = I.of(70), ZERO
    for j in range(1, 5):
        weight = 2*comb(8, 4+j)*exp_interval(-beta*u*j*j/2)
        total += weight
        raw += weight*(2*j*j+j**4)/2
    return upper(4*square(u)*raw/total)


@dataclass(frozen=True)
class Bounds:
    beta: I
    gamma: I
    ell: I
    # (ω+d, ω, ω(1+d(ω/√3)/(ω/√3))³) for each retained frequency.
    data: tuple


def bath_bounds(mat, beta, gamma, terms):
    if beta.a <= 0 or gamma.a < 0 or terms < 1:
        raise ValueError("Choose positive beta, nonnegative damping and at least one term")
    trace, rows = ZERO, []
    for j in range(terms):
        w = (2*j+1)*PI/beta
        d = d_upper(mat, w, gamma)
        trace += d/(lower(w)+d)
        x = w/root(I.of(3))
        ratio = 1+d_upper(mat, x, gamma)/x
        rows.append((upper(w+d), w, upper(w*ratio*square(ratio))))
    # Midpoint on each omitted cell underestimates the integral of 1/t².
    tail = mat.mass*beta/(square(PI)*terms)
    ell = upper(4*trace/beta+tail)
    return Bounds(beta, gamma, ell, tuple(rows))


def mass_bound(mat, bounds, u, atom):
    """Upper C by monotonicity of the scalar equation. Dyadic bisection."""
    moment = upper(3*mat.mass+6*square(bounds.ell)+atom)
    constants = []
    for w_plus_d, w, alt in bounds.data:
        inv = min((w+moment/w).b, (alt+atom/w).b)
        constants.append(w_plus_d.b*inv)
    # An admissible C satisfies C-7/4+sum 12 U C/(beta*((ω+d)/p+U² C)) ≤ 0.
    # The minimum in U for each summand is at one of the endpoints.
    left, right = UNIT//4, 7*UNIT//4
    while right-left > 1:
        c = (left+right)//2
        total = c*SCALE//UNIT-7*SCALE//4
        for k in constants:
            # u endpoints and beta are scaled by SCALE, k by SCALE².
            base = UNIT*k
            endpoint = u.a if base >= u.a*u.b*c else u.b
            total += 12*endpoint*c*SCALE**3//(bounds.beta.b*(base+endpoint*endpoint*c))
        if total > 0:
            right = c
        else:
            left = c
    return I.of(Q(right, UNIT)), moment


def kinetic_lower(mat, bounds, u, cap):
    """Bound b=−⟨T_a⟩ by the complete positive Matsubara sum of rational minors."""
    eps = ONE/50
    factor = ONE+eps
    expo = exp_interval(-bounds.beta*u/2)
    thermal = lower((1-expo)/(1+expo))
    b = ZERO
    for a, ad, a2 in mat.groups:
        k = (ad/a+square(bounds.gamma)/(4*eps))/factor
        m = a2/(a*factor)
        b += a/(factor*root(square(u*root(cap)+root(k))+m))
    return lower(b*thermal)


def margin(mass, u, b, cap, moment, pieces=32):
    """Lower bound for exact minus IPT second moment of S/U², in meV²."""
    if (mass.a <= 0 or min(u.a, b.a) <= 0 or not SCALE//4 < cap.b <= 7*SCALE//4
            or moment.a < mass.b or pieces < 1):
        raise ValueError("Unusable comparison")
    end = cap-ONE/4
    shift = 6*u*b+8*square(b)
    coef = mass-moment
    worst = None
    # Each interval (a,d] is covered. At δ=0 the hopping must vanish.
    for j in range(pieces):
        a, d = end*j/pieces, end*(j+1)/pieces
        left = min((a*(2-a)).a, (d*(2-d)).a)
        gap = (shift+square(u)*I(left, left)-4*u*root(mass)*d+
               (d+ONE/4)*coef+9*square(b)/d)
        worst = gap.a if worst is None else min(worst, gap.a)
    return I(worst, worst)


def certify(mat, bounds, u):
    if u.a <= 0:
        raise ValueError("Need positive U")
    atom = atomic_upper(bounds.beta, u)
    cap, m2 = mass_bound(mat, bounds, u, atom)
    b = kinetic_lower(mat, bounds, u, cap)
    return dict(atomic=atom, moment=m2, cap=cap, b=b, gap=margin(mat.mass, u, b, cap, m2))
