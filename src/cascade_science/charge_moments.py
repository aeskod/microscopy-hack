"""SU(8) charge moment hull and next self-energy moment on the imaginary axis.

Every inequality is necessary for an equilibrium completion. All comparisons
use integers on outward-rounded grids. A failed inequality is a witness about
the supplied frequency disks, not a convergence proof for a generating code.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from math import prod

from .hexagon_bounds import PI
from .ipt_box import C, I, ONE, ZERO
from .ipt_exclusion import square
from .rational_bounds import G, S, pi_bounds
from .thermal_polynomial import sqrt_bound


HALF = ONE/2


class Incompatible(ArithmeticError):
    """An empty necessary interval is already a contradiction."""


def intersect(a, b, message):
    lo, hi = max(a.a, b.a), min(a.b, b.b)
    if lo > hi:
        raise Incompatible(message)
    return I(lo, hi)


def pm(a):
    return I(-a.radius(), a.radius())


def mag(a):
    return I(0, a.radius())


def rational(q, scale):
    return I.of(Q(q, scale))


def hybrid_cap(theta, gamma, prime, lam):
    """Uniform upper mass, using the analytic cutoff for every k in the zone."""
    theta, gamma, prime, lam = map(Q, (theta, gamma, prime, lam))
    if not 0 < theta <= 2 or lam < 0:
        raise ValueError("Outside the material range")
    # r/R in [0,1]. sin(x)<=x. Use exp(y)>=sum_{i=0}^5 y^i/i!.
    p, q = pi_bounds()
    mx = (prime*Q("1.703")*theta*q/180)**2
    b = (lam*4*p/3)**2
    bounds = []
    for j in range(128):
        y = b*j/128
        lower = 1+y*(1+y/2*(1+y/3*(1+y/4*(1+y/5))))
        bounds.append((gamma*gamma+mx*(j+1)/128)/lower)
    return max(bounds).__ceil__()


@lru_cache(maxsize=32)
def moments(beta, size):
    """First three even sums and an upper bound on the cubic tail."""
    b = I.of(beta)
    t2, t4, t6 = b/4, b*b*b/48, b*b*b*b*b/480
    for j in range(size):
        w = (2*j+1)*PI/b
        s = square(w.inv())
        t2 -= 2*s/b
        t4 -= 2*s*s/b
        t6 -= 2*s*s*s/b
    if min(t2.a, t4.a, t6.a) <= 0:
        raise ArithmeticError("Insufficient precision for the analytic tail")
    return (t2, t4, t6), t2*b/((2*size+1)*PI)


def nodes(size):
    """Store a geometric subsequence and the last mode, not all raw data."""
    return list(dict.fromkeys([size-1]+[size//(2**i)-1 for i in range(1, 6) if size//(2**i) >= 4]))


def statistics(g, sigma):
    """Dyadic sufficient statistics for G, SG, S+S²G and the hopping trace."""
    import numpy as np
    if not all(np.asarray(v).dtype.kind in "fc" and np.can_cast(np.asarray(v).dtype, np.complex128) for v in (g, sigma)):
        raise TypeError("Centers must be representable in complex128")
    if (len(g) != len(sigma) or len(g) < 4 or not np.isfinite([g, sigma]).all()
            or np.ndim(g) != 1):
        raise ValueError("Require equal, finite nonempty data vectors")
    keys = set(nodes(len(g)))
    occ = sg = num = zg = zsg = 0
    ga = sa = s2 = grad = wga = wsa = 0
    selected = {}
    for j, (x, y) in enumerate(zip(g, sigma, strict=True)):
        a, b = round(float(x.real)*G), round(float(x.imag)*G)
        c, d = round(float(y.real)*S), round(float(y.imag)*S)
        l, m = a*c-b*d, a*d+b*c
        occ += a
        sg += l
        num += c*G*S+c*l-d*m
        zg -= (2*j+1)*b
        zsg -= (2*j+1)*m
        ga += abs(a)+abs(b)
        sa += abs(c)+abs(d)
        grad += abs(G*S+2*l)+abs(2*m)
        s2 += c*c+d*d
        wga += (2*j+1)*(abs(a)+abs(b))
        wsa += (2*j+1)*(abs(c)+abs(d))
        if j in keys:
            selected[j] = (a, b, c, d)
    return dict(size=len(g), occ=occ, sg=sg, num=num, zg=zg, zsg=zsg, ga=ga, sa=sa,
                s2=s2, grad=grad, wga=wga, wsa=wsa,
                endpoints=[selected[j] for j in nodes(len(g))])


@dataclass(frozen=True)
class Entry:
    j: int
    w: I
    green: C
    sigma: C
    composite: C


@dataclass(frozen=True)
class Prefix:
    occ: I
    sg: I
    composite: I
    zg: I
    zsg: I
    data: list


def unpack(stats, beta, interaction, eg, es):
    n = stats["size"]
    e, f = I.of(Q(eg)+Q(1, G)), I.of(Q(es)+Q(1, S))
    if (type(n) is not int or n < 4 or min(e.a, f.a, beta.a, interaction.a) <= 0
            or min(stats[k] for k in ("ga", "sa", "s2", "grad", "wga", "wsa")) < 0):
        raise ValueError("Invalid statistics or model")
    a, u2 = 2*ONE/beta, square(interaction)

    def value(key, scale):
        return rational(stats[key], scale)

    def errors(first, second, weight):
        return value(first, G)*f+value(second, S)*e+weight*e*f

    def berr(ga, sa, s2, grad, count=1):
        # d(S+S²G)=(1+2SG)dS+S²dG. Include all nonlinear terms.
        return grad*f+s2*e+ga*square(f)+2*sa*f*e+count*e*square(f)

    occ = a*(value("occ", G)+pm(n*e))
    sg = a*(value("sg", G*S)+pm(errors("ga", "sa", n)))
    error = berr(value("ga", G), value("sa", S), value("s2", S*S), value("grad", G*S), n)
    num = a*(value("num", G*S*S)+pm(error))/u2
    zg = a*(PI/beta*(value("zg", G)+pm(n*n*e))-n)
    zsg = a*PI/beta*(value("zsg", G*S)+pm(errors("wga", "wsa", n*n)))
    data = []
    for j, (gr, gi, sr, si) in zip(nodes(n), stats["endpoints"], strict=True):
        l, m = gr*sr-gi*si, gr*si+gi*sr
        rest = berr(rational(abs(gr)+abs(gi), G), rational(abs(sr)+abs(si), S),
                    rational(sr*sr+si*si, S*S), rational(abs(G*S+2*l)+2*abs(m), G*S))
        b = C(rational(sr*G*S+sr*l-si*m, G*S*S)+pm(rest),
              rational(si*G*S+sr*m+si*l, G*S*S)+pm(rest))
        data.append(Entry(j, (2*j+1)*PI/beta,
                          C(rational(gr, G)+pm(e), rational(gi, G)+pm(e)),
                          C(rational(sr, S)+pm(f), rational(si, S)+pm(f))/u2, b/u2))
    return Prefix(occ, sg, num, zg, zsg, data)


def lagrange(data):
    """Expansion of prod E²/(E²+w_j²) as 1-sum c_j w_j²/(E²+w_j²)."""
    squares = [(2*v.j+1)**2 for v in data]
    if not 1 <= len(set(squares)) == len(data) <= 3:
        raise ValueError("Choose up to three different frequencies")
    return [I.of(prod(Q(a, a-b) for b in squares if a != b)) for a in squares]


def extrapolate(data, key, powers):
    """Known part of the trace tail, sampled mass and first moment.

    Remaining trace error <= (total - sampled mass)/2. For the first moment
    the Cauchy-Schwarz bound additionally uses the positive second moment.
    """
    shift = weight = first = ZERO
    t2, t4, t6 = powers
    for entry, c in zip(data, lagrange(data), strict=True):
        z = getattr(entry, key)
        w2 = square(entry.w)
        others = [square(t.w) for t in data if t.j != entry.j]
        factor = t2-t4*sum(others, ZERO)
        if len(others) == 2:
            factor += t6*prod(others)
        shift += c*w2*factor*z.re
        weight -= c*entry.w*z.im
        first -= c*w2*z.re
    return shift, weight, first


def choices(count):
    for i in range(count):
        yield (i,)
        if i+1 < count:
            yield (i, i+1)
        if i+2 < count:
            yield (i, i+1, i+2)


def remainder(expansions, mass, name):
    result = pm(mass/2)
    for shift, weight, _ in expansions:
        if weight.a > mass.b:
            raise Incompatible(name+" mass")
        r = I(0, mass.b-weight.a)
        result = intersect(result, shift+pm(r/2), name+" tail")
    return result


def charge_caps(n):
    return 7*(HALF*HALF-square(n-HALF))


def facets(n, t, mass, r):
    """r=Tr B without its contact term. k indexes the roots k and k+1."""
    result = {}
    for k in range(8):
        y = 7*n-k
        if k:
            result["P"+str(k)] = mass/2+r+(2*y+1)*t+y*(y+1)*n
        if k < 7:
            result["H"+str(k)] = mass/2-r-(2*y-1)*t+y*(y-1)*(1-n)
    return result


def charge_bound(prefix, u, beta, size):
    values = prefix.data
    powers, _ = moments(beta, size)
    t2 = powers[0]
    sets = [[values[j] for j in idx] for idx in choices(len(values))]
    gd, sd, bd = ([extrapolate(sub, key, powers) for sub in sets]
                  for key in ("green", "sigma", "composite"))
    gtail = remainder(gd, ONE, "G")
    n = intersect(HALF+prefix.occ+gtail, I.of(0, 1), "n")
    mass = I(0, charge_caps(n).b)
    low = max(0, max(w.a for _, w, _ in sd+bd))
    if low > mass.b:
        raise Incompatible("interaction mass")
    mass = I(low, mass.b)
    w = values[0].w
    d_g = 1+w*values[0].green.im
    if d_g.b < 0:
        raise Incompatible("G deficit")
    for _ in range(7):
        # omega² Re(S G)/U² lies between -C and
        # -C + 3/2*(D_S/U² + C D_G) on every remaining frequency.
        d_s = mass+w*values[0].sigma.im
        if d_s.b < 0:
            raise Incompatible("S deficit")
        err = 3*(d_s+mass*d_g)/2
        correction = I(0, max(0, err.b))
        t = prefix.sg/u+u*t2*(correction-mass)
        if t.a > 0:
            raise Incompatible("positive trace")
        t = I(t.a, min(0, t.b))
        mass = intersect(mass, charge_caps(n)+6*t, "charge mass")
    r = prefix.composite+remainder(bd, mass, "B")
    return n, t, mass, r, sd


def first_bound(prefix, n, t, mass, r, measurements, u, beta, size, mu, cap):
    """Two required intervals for the first moment of S/U² using no sampled Delta."""
    powers, t3 = moments(beta, size)
    h = 7*(n-HALF)
    e = u*h-mu
    skew = 5*r+(1-2*n)*(7*charge_caps(n)/2+28*t)
    # Tr Delta G and Tr Delta S G/U, via Dyson on the prefix.
    dg = prefix.zg-e*prefix.occ-prefix.sg+pm(cap*powers[0])
    ds = (prefix.zsg-e*prefix.sg)/u-u*prefix.composite+pm(cap*u*mass*t3)
    required = e*mass+u*skew+2*(ds+h*dg)
    # Bound ||[F,H]|| in the thermal anticommutator norm. For X=Q-7n,
    # X²(X+7n)(7(1-n)-X)>=0 controls the unknown fourth moment.
    fourth = 7*(1-2*n)*skew+7*charge_caps(n)*mass
    a = (square(e)+cap)*mass+2*e*u*skew+square(u)*fourth
    if a.b < 0:
        raise Incompatible("fourth moment")
    upper = square(sqrt_bound(a)+7*sqrt_bound(cap))-square(u*mass)
    if upper.b < 0:
        raise Incompatible("spectral second moment")
    m2 = I(0, upper.b)
    actual = pm(sqrt_bound(m2*mass))
    for _, weight, first in measurements:
        d = I(0, mass.b-weight.a)
        actual = intersect(actual, first+pm(sqrt_bound(d*m2)), "first moment")
    for point in prefix.data:
        # For an individual point sup |x|/(omega²+x²) = 1/(2 omega).
        actual = intersect(actual, -square(point.w)*point.sigma.re+pm(m2/(2*point.w)), "first moment")
    return required, actual, skew, dg, ds, m2


def certify(stats, beta, interaction, eg, es, *, mu_f=None, emu=Q(".01"), variance=None):
    """Independent intervals. Only the optional next-moment test needs mu_f and a bath mass cap."""
    beta, interaction, eg, es = map(Q, (beta, interaction, eg, es))
    if (beta <= 0 or interaction <= 0 or min(eg, es, Q(emu)) < 0 or (mu_f is None) != (variance is None)
            or (variance is not None and Q(variance) < 0)):
        raise ValueError("Invalid energies, uncertainties or bath mass")
    u = I.of(interaction)
    values = unpack(stats, I.of(beta), u, eg, es)
    n, t, mass, r, sd = charge_bound(values, u, beta, stats["size"])
    result = dict(n=n, t=t, mass=mass, r=r, D=square(n)+t/7)
    result["triple"] = (mass/2+r+(98*n-7)*result["D"]-49*square(n)*n)/42
    result.update(facets(n, t, mass, r))
    if mu_f is not None:
        mu = I.of(Q(mu_f)-Q(emu), Q(mu_f)+Q(emu))
        required, actual, x3, dg, ds, m2 = first_bound(values, n, t, mass, r, sd, u, beta,
                                                     stats["size"], mu, I.of(variance))
        result.update(required=required, measured=actual, difference=actual-required,
                      skew=x3, dg=dg, ds=ds, m2=m2)
    return result
