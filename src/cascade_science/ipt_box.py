"""An existence certificate for an unphysical root of the continuous impurity IPT.

The enclosure uses integer interval operations, exact rational interpolation
weights, and a uniform operator bound for the unsummed part of thermal traces.
No approximate eigendecomposition or floating point enters the decision.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, product
from math import comb, prod

from .rational_bounds import pi_bounds

SCALE = 1 << 224


@dataclass(frozen=True, slots=True)
class I:
    """Closed interval [a,b]/SCALE. Arithmetic always rounds outwards."""
    a: int
    b: int

    def __post_init__(self):
        if self.a > self.b or type(self.a) is not int or type(self.b) is not int:
            raise ValueError("Invalid integer enclosure")

    @staticmethod
    def of(lo, hi=None):
        if hi is None:
            hi = lo
        if Q(lo) > Q(hi):
            raise ValueError("Empty interval")
        return I((Q(lo)*SCALE).__floor__(), (Q(hi)*SCALE).__ceil__())

    def __add__(self, y):
        if type(y) is int:
            return I(self.a+y*SCALE, self.b+y*SCALE)
        if isinstance(y, I):
            return I(self.a+y.a, self.b+y.b)
        return NotImplemented

    __radd__ = __add__

    def __neg__(self):
        return I(-self.b, -self.a)

    def __sub__(self, y):
        return self+(-y)

    def __rsub__(self, y):
        return (-self)+y

    def __mul__(self, y):
        if type(y) is int:
            return I(self.a*y, self.b*y) if y >= 0 else I(self.b*y, self.a*y)
        if not isinstance(y, I):
            return NotImplemented
        t = (self.a*y.a, self.a*y.b, self.b*y.a, self.b*y.b)
        return I(min(t)//SCALE, -((-max(t))//SCALE))

    __rmul__ = __mul__

    def inv(self):
        if self.a <= 0 <= self.b:
            raise ArithmeticError("Zero in denominator")
        return I(SCALE**2//self.b, -((-SCALE**2)//self.a))

    def __truediv__(self, y):
        if type(y) is int and y > 0:
            return I(self.a//y, -((-self.b)//y))
        return self*y.inv()

    def radius(self):
        """Upper bound for absolute value, in units of the integer grid."""
        return max(abs(self.a), abs(self.b))

    def fractions(self):
        return Q(self.a, SCALE), Q(self.b, SCALE)


ZERO = I.of(0)
ONE = I.of(1)


@dataclass(frozen=True, slots=True)
class C:
    re: I
    im: I = ZERO

    def __add__(self, y):
        return C(self.re+y.re, self.im+y.im) if isinstance(y, C) else C(self.re+y, self.im)

    __radd__ = __add__

    def __neg__(self):
        return C(-self.re, -self.im)

    def __sub__(self, y):
        return self+(-y)

    def __rsub__(self, y):
        return (-self)+y

    def __mul__(self, y):
        if isinstance(y, C):
            return C(self.re*y.re-self.im*y.im, self.re*y.im+self.im*y.re)
        return C(self.re*y, self.im*y)

    __rmul__ = __mul__

    def inv(self):
        r = (self.re*self.re+self.im*self.im).inv()
        return C(self.re*r, -self.im*r)

    def __truediv__(self, y):
        return self*y.inv()


def exp_interval(x):
    """Taylor on [-1/2,1/2], then twelve squarings. Expand endpoints separately."""
    if x.radius() > 2048*SCALE:
        raise ValueError("Exponential argument outside the proof range")

    def endpoint(v):
        h = I(v, v)/4096
        p = ONE
        for j in range(36, 0, -1):
            p = 1+h*p/j
        # e^(1/2) < 2, 2*(1/2)^37/37! < 2^-150.
        p += I(-(SCALE >> 150), SCALE >> 150)
        for _ in range(12):
            p = p*p
        return p
    return I(endpoint(x.a).a, endpoint(x.b).b)


# Near Chebyshev nodes. Only their exact rational values matter.
NODES = tuple(Q(j, 10**6) for j in (
    1071, 9607, 26535, 51564, 84265, 124080, 170327, 222215, 278856, 339280, 402455, 467298,
    532702, 597545, 660720, 721144, 777785, 829673, 875920, 915735, 948436, 973465, 990393, 998929))


def interpolation_bound(parts=256):
    """Rigorous supremum of prod |s-a|/(1+a) on 0 <= s <= 1."""
    return max(prod(max(abs(left-a), abs(right-a))/(1+a) for a in NODES)
               for left, right in ((Q(j, parts), Q(j+1, parts)) for j in range(parts)))


def cardinal(a):
    """Lagrange polynomial on NODES, in ascending powers."""
    c = [Q(1)]
    for b in NODES:
        if b != a:
            c = [(x-y*b)/(a-b) for x, y in zip([Q(0)]+c, c+[Q(0)], strict=True)]
    return c


def sums(size):
    """Exact power sums on 0,1/size,...,(size-1)/size."""
    powers = []
    for k in range(len(NODES)):
        top = size**(k+1)-sum(comb(k+1, i)*v for i, v in enumerate(powers))
        if top % (k+1):
            raise ArithmeticError("Invalid power sum")
        powers.append(top//(k+1))
    return [Q(v, size**i) for i, v in enumerate(powers)]


@lru_cache
def quadrature(levels=52):
    """Fermionic positive half-grid. Return exact indices and counting weights."""
    if type(levels) is not int or not 7 <= levels <= 64:
        raise ValueError("Invalid number of dyadic levels")
    cards = [cardinal(a) for a in NODES]
    nodes = [(Q(i), Q(1)) for i in range(64)]
    for level in range(6, levels):
        m = 2**level
        moments = sums(m)
        for a, c in zip(NODES, cards, strict=True):
            weight = sum(x*y for x, y in zip(c, moments, strict=True))
            nodes.append((m*(1+a), weight))
    if sum(w for _, w in nodes) != 2**levels:
        raise ArithmeticError("Inconsistent interpolation weights")
    return nodes, (levels-6)*interpolation_bound()/pi_bounds()[0]


@dataclass(frozen=True)
class Data:
    beta: I
    u: I
    mu: I
    shift: I
    # The two bath energies and couplings are fixed rational constants.
    energy: tuple[Q, Q]
    coupling: tuple[Q, Q]

    def __post_init__(self):
        if (self.energy[0] >= self.energy[1] or min(self.coupling) <= 0 or min(self.u.a, self.beta.a) <= 0
                or any(type(v) is not Q for v in self.energy+self.coupling)):
            raise ValueError("Invalid physical data")


def weiss_energies(data, mt):
    """Isolate three poles by monotonicity in energy and in the Weiss parameter."""
    e0, e1 = data.energy
    v0, v1 = data.coupling

    def isolate(m, lo, hi):
        def f(e):
            return e+m-v0*v0/(e-e0)-v1*v1/(e-e1)
        if lo != e0 and lo != e1 and f(lo) >= 0:
            raise ValueError("Lower bound failed")
        if hi != e0 and hi != e1 and f(hi) <= 0:
            raise ValueError("Upper bound failed")
        for _ in range(144):
            mid = (lo+hi)/2
            if f(mid) < 0:
                lo = mid
            else:
                hi = mid
        return lo, hi

    lower, upper = mt.fractions()
    edge = 1+max(abs(e0), abs(e1), abs(lower), abs(upper))+v0+v1
    ends = (-edge, e0, e1, edge)
    for left, right in zip(ends, ends[1:]):
        yield I.of(isolate(upper, left, right)[0], isolate(lower, left, right)[1])


def triples(data, mt):
    """Normalized second-order poles, weights and derivatives w.r.t. mt."""
    bath = [(I.of(e), I.of(v*v)) for e, v in zip(data.energy, data.coupling, strict=True)]
    modes = []
    for e in weiss_energies(data, mt):
        inv = [((e-a).inv(), v2) for a, v2 in bath]
        w = (1+sum(v2*h*h for h, v2 in inv)).inv()
        de = -w
        dw = -2*w*w*w*sum(v2*h*h*h for h, v2 in inv)
        f = (1+exp_interval(data.beta*e)).inv()
        df = -data.beta*f*(1-f)*de
        filled, holes = w*f, w*(1-f)
        dfilled, dholes = dw*f+w*df, dw*(1-f)-w*df
        modes.append((e, de, filled, holes, dfilled, dholes))
    n, dn = sum(row[2] for row in modes), sum(row[4] for row in modes)
    q, dq = n*(1-n), dn*(1-2*n)
    raw = []
    for i, j, k in product(range(3), repeat=3):
        if j < i:
            continue
        a, b, c = modes[i], modes[j], modes[k]
        p, dp = ZERO, ZERO
        for y, z in ((2, 3), (3, 2)):
            p += a[y]*b[y]*c[z]
            dp += a[y+2]*b[y]*c[z]+a[y]*b[y+2]*c[z]+a[y]*b[y]*c[z+2]
        factor = 2 if j != i else 1
        w = factor*p/q
        raw.append((a[0]+b[0]-c[0], a[1]+b[1]-c[1], w, (factor*dp-w*dq)/q))
    norm = sum(row[2] for row in raw)
    if not (norm.a <= SCALE <= norm.b and n.a > 0 and n.b < SCALE):
        raise ArithmeticError("Invalid thermal normalization")
    return n, dn, raw


def atomic_data(data):
    mu = data.mu+data.shift
    energies = [data.u*(j-4)*(j-4)/2-mu*(j-4) for j in range(9)]
    ref = min(e.a for e in energies)
    prob = [comb(8, j)*exp_interval(-data.beta*(e-I(ref, ref))) for j, e in enumerate(energies)]
    z = sum(prob)
    weights = [(prob[j]*(8-j)+prob[j+1]*(j+1))/(8*z) for j in range(8)]
    poles = [data.u*(2*j-7)/2-mu for j in range(8)]
    v = [(i, j, weights[i]*weights[j]*(j-i)**2) for i, j in combinations(range(8), 2)]
    variance = sum(row[2] for row in v)
    if variance.a <= 0:
        raise ArithmeticError("Unresolved atomic variance")
    return poles, weights, [(i, j, p/variance) for i, j, p in v]


def residual(data, mt, x, levels, derivative=True):
    """Enclose two finite-quadrature residuals and their analytic derivatives."""
    n, dn, raw = triples(data, mt)
    u = data.u
    poles, prob, pairs = atomic_data(data)
    pi = I.of(*pi_bounds())
    h = data.mu-7*u*(n-ONE/2)
    vs = [(I.of(e), I.of(v*v)) for e, v in zip(data.energy, data.coupling, strict=True)]
    grid, interp = quadrature(levels)
    a = b = am = ax = bm = bx = ZERO
    for loc, mult in grid:
        z = C(ZERO, pi*I.of(2*loc+1)/data.beta)
        weight = 2*I.of(mult)/data.beta
        delta = sum(v2*(z-e).inv() for e, v2 in vs)
        y = [z/(z-e) for e in poles]
        inv_at = (z*sum(p*t for p, t in zip(prob, y, strict=True))
                  / sum(v*y[i]*y[j] for i, j, v in pairs))
        # L = z p2 = 1+sum w e/(z-e). This form uses the known normalization
        # and avoids spurious leading derivatives at arbitrarily high frequency.
        diff, slope = C(ZERO), C(ZERO)
        for e, de, w, dw in raw:
            inv = (z-e).inv()
            diff += (w*e)*inv
            if derivative:
                slope += (dw*e)*inv+(w*de)*z*inv*inv
        ell = 1+diff
        unit = (inv_at-z*diff/ell-mt-data.shift).inv()
        sx = u*u*unit
        s = x*sx
        g = (z+h-delta-s).inv()
        a += weight*g.re
        b += weight*(s*g).re
        if derivative:
            sm = s*unit*(1+z*slope/(ell*ell))
            gm = g*g*(7*u*dn+sm)
            gx = g*g*sx
            am += weight*gm.re
            ax += weight*gx.re
            bm += weight*(sm*g+s*gm).re
            bx += weight*(sx*g+s*gx).re
    f = [ONE/2+a-n, 7*n*(1-n)+6*b/u-x]
    jac = [[am-dn, ax], [7*dn*(1-2*n)+6*bm/u, 6*bx/u-1]] if derivative else None
    if x.a <= 0:
        raise ArithmeticError("Nonpositive self-energy mass")
    # Errors bound the function, not its derivatives. The omitted tail uses
    # |Re G| <= sqrt(m2)/omega^2, |SG| <= C/omega^2.
    cap = x*u*u
    bound = I.of(Q(h.radius(), SCALE))+u*(1+x)+I.of(sum(data.coupling))
    j = Q(2**levels)-Q(1, 2)
    tail = data.beta/I.of(2*pi_bounds()[0]**2*j)
    errors = [I.of(interp)+tail*bound, 6*(I.of(interp)*u*(1+x)+tail*cap)/u]
    return f, jac, n, errors


def symmetric(x):
    return I(-x.radius(), x.radius())


def certificate(data, center, radii, levels=52):
    """Brouwer inclusion for the continuum equations, not the truncated sums.

    Precondition with a fixed rational matrix of nonzero determinant.
    The finite interpolant supplies function and derivative enclosures.
    The remaining term only needs a uniform bound on its value.
    """
    if len(center) != 2 or len(radii) != 2 or min(map(Q, radii)) <= 0:
        raise ValueError("Need positive half-widths for a two-dimensional box")
    center = [Q(v) for v in center]
    width = [I.of(-Q(r), Q(r)) for r in radii]
    mid = [I.of(v) for v in center]
    mt, x = box = [a+b for a, b in zip(mid, width, strict=True)]
    if mt.a >= mt.b or x.a <= 0:
        raise ValueError("Invalid box")
    f0, _, _, _ = residual(data, *mid, levels, derivative=False)
    _, jac, n, error = residual(data, *box, levels)
    # Use the inverse of the midpoint Jacobian of the interpolant, rounded
    # to an exact rational matrix. Sign tests below do not assume it is close.
    (a, b), (c, d) = [[Q(y.a+y.b, 2*SCALE) for y in row] for row in jac]
    det = a*d-b*c
    if not det:
        raise ArithmeticError("Singular preconditioner")
    pre = [[I.of(t/det) for t in row] for row in ((d, -b), (-c, a))]
    checked = pre[0][0]*pre[1][1]-pre[0][1]*pre[1][0]
    if checked.a <= 0 <= checked.b:
        raise ArithmeticError("Preconditioner is not verifiably invertible")
    image = []
    for i in range(2):
        offset = -sum(pre[i][j]*(f0[j]+symmetric(error[j])) for j in range(2))
        for k in range(2):
            value = int(i == k)-sum(pre[i][j]*jac[j][k] for j in range(2))
            offset += value*width[k]
        image.append(offset)
    inside = all(Q(v.radius(), SCALE) < Q(r) for v, r in zip(image, radii, strict=True))
    # At any zero in this box the IPT coefficient relates D to n and x.
    pair = (x/7-n+7*n*n)/6
    k = (8*n.a)//SCALE
    if not 0 <= n.a <= n.b <= SCALE:
        raise ValueError("Invalid charge")
    # D_min is continuous piecewise linear and nondecreasing, including
    # across integer sectors. Use both endpoints, even at particle-hole symmetry.
    def minimum(v):
        sector = int(8*v)
        return sector*(16*v-sector-1)/56
    margin = pair-I.of(*map(minimum, n.fractions()))
    return dict(inside=inside, excluded=inside and margin.b < 0, k=k, n=n, pair=pair,
                margin=margin, x=x, mt=mt, residual=f0, jac=jac, pre=pre,
                error=error, image=image, widths=width, levels=levels)


def example(local=False, simple=False):
    """Fixed rational input near the two-resolvent projection at nu=2."""
    if simple:
        d = Data(I.of(1), I.of("58.16"), I.of(94), I.of(0 if local else 15),
                 (Q(-24), Q(21)), (Q(10), Q(12)))
        center = (("-0.17392724996", "0.29533761341") if local else
                  ("-0.17709751147", "0.29406905689"))
    else:
        d = Data(I.of("1.00038949325393"), I.of("58.16"), I.of("93.78905364951"),
                 I.of(0 if local else "15.07406409048"),
                 (Q("-23.56469760215"), Q("20.94718673995")),
                 (Q("10.24483337367"), Q("12.08399715725")))
        center = (("0.01307062553", "0.29793797570") if local else
                  ("0.00909937918", "0.29638006089"))
    return d, center, ("1e-7", "1e-7")
