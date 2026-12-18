"""Continuation certificate for the continuous-zone THF/modified-IPT equations.

The image of every possible zero is enclosed, including contributions of all
Matsubara coordinates outside the finite-dimensional continuation box.
"""
from dataclasses import dataclass
from fractions import Fraction as Q

from .affine_disks import A, U, RATIO, length, scalar, up
from .hexagon_bounds import MASS, PI, V
from .ipt_box import C, I, ONE, SCALE, ZERO
from .ipt_exclusion import dominant_lines, inverse, square
from .ipt_neighborhood import Family
from .thermal_jets import conj
from .thermal_polynomial import sqrt_bound


LOCAL_U = I.of("58.16")
W = I.of("47.955")
DENSITY_V = I.of("49.25344797926163")
IUNIT = C(ZERO, ONE)


def above(z):
    return I(0, z.radius())


def radius(w):
    return up(w.radius(), RATIO)


def positive(q):
    """Interpret integer bound on the affine grid as a point on the finer grid."""
    if q < 0:
        raise ValueError("Negative bound")
    return I(q*RATIO, q*RATIO)


def missing(beta, size):
    """T_p=2/beta sum_(j>=size) omega_j^-p via integral test and T_2 identity."""
    t = beta/4
    for j in range(size):
        t -= 2*beta/square((2*j+1)*PI)
    rows = {2: t}
    a, b = I.of(Q(size)-Q(1, 2)), I.of(Q(size)+Q(1, 2))
    for power in range(3, 7):
        left = 2*ONE/(beta*(power-1))
        right = left
        for _ in range(power-1):
            left /= b
            right /= a
        val = I(left.a, right.b)
        for _ in range(power):
            val *= beta/(2*PI)
        rows[power] = val
    if any(v.a <= 0 for v in rows.values()):
        raise ArithmeticError("Thermal tail lower bound not resolved")
    return rows


@dataclass
class Grid:
    beta: I
    n: I
    m: I
    x: I
    c: I
    variance: I
    rows: list
    thermal: dict
    radial2: I = I.of(Q(5, 12))
    damping: I = ONE
    filling: I = I.of(2)
    interaction: I = LOCAL_U

    def __post_init__(self):
        self.size = len(self.rows)
        self.z = [C(ZERO, (2*j+1)*PI/self.beta) for j in range(self.size)]
        self.tail = missing(self.beta, self.size)
        self.scale = 2*ONE/self.beta
        self.omega = (2*self.size+1)*PI/self.beta
        self.lat = []
        self.residual = []
        for j, ((f, c), (gf, gc, ff, fc, cc)) in enumerate(self.rows):
            d = f-inverse(gf)
            ig = square_complex(inverse(gf))
            self.lat.append((d, 1+ff*ig, fc*ig, gc, fc*I.of(".5"), cc))
            self.residual.append(scalar(d-self.thermal["delta"][j]).norm())
        if not (self.omega.a > 6000*SCALE and self.variance.b <= 729*SCALE and
                0 <= self.damping.a <= self.damping.b <= SCALE and
                0 < self.beta.a <= self.beta.b <= 2*SCALE):
            raise ValueError("Inadequate frequency or material bounds")


def square_complex(z):
    return z*z


def params(g, radii):
    n, m, x, mc = (A.var(radii, j, t) for j, t in enumerate((g.n, g.m, g.x, g.c)))
    vf = 8*n-4
    vc = scalar(g.filling)-vf
    shift = vc*W
    mf = mc+vf*W+vc*(DENSITY_V-W)
    h = mf-vf*(7*g.interaction/8)
    strength = x*square(g.interaction)
    if not (strength.real_interval().a > 0 and strength.norm() <= 1100*U and
            h.norm() <= 11*U and mc.norm() <= 15*U and m.norm() <= U
            and (mc-g.c).norm()*10 <= U
            and n.real_interval().a > SCALE//2 and n.real_interval().b < 85*SCALE//100):
        raise ArithmeticError("Candidate exceeds the uniform moment bounds")
    return n, m, x, mc, shift, mf, h, strength


def ambient_high(g, k, mc, h):
    """First enclosure of the unconstrained Matsubara coordinates at a homotopy zero."""
    out = []
    for j in range(k, g.size):
        w = g.z[j].im
        # Each endpoint's f component of the compressed resolvent acting on
        # the coupling vector costs another ||V_fc||/omega <= 79/omega.
        df = above(positive(h.span))+2100*ONE/w
        err = (positive(mc.span)+square(79*ONE/w)*df)*729/square(w)
        out.append(g.residual[j]+radius(err))
    return out


def tail_traces(g, h, mc, strength, occ, sg, charge):
    """Remainders of centered G, S*G and the c-block trace, at any possible zero."""
    t = g.tail
    occ = (occ+h*t[2]).widen(radius(250000*t[4]))
    sg = sg-strength*t[2]+strength*I(0, (35000*t[4]).b)
    # Normalized c trace of L³, with L=H-diag(h-S,h-S,c0,...,c0).
    # The term S*A/2 is bounded in the order-five remainder.
    kcc = square(V)*g.radial2+square(MASS)/2
    real3 = -mc*mc*mc+3*mc*square(g.damping)-3*mc*kcc-(2*mc+h)*(g.variance/2)
    rem = 65000000*t[5]+200**5*t[6]
    charge = (charge+mc*(t[2]-2*g.damping*t[3])+real3*t[4]).widen(radius(rem))
    return occ, sg, charge


def responses(g, radii, coeffs, corrections, high):
    """Affine expansions for all possible zeros in this cylinder."""
    k = (len(radii)-4)//2
    n, m, x, mc, shift, mf, h, strength = params(g, radii)
    n0, ek = auxiliary(g, radii, high, m)
    if n0.real_interval().a*100 < 70*SCALE or n0.real_interval().b*100 > 72*SCALE:
        raise ArithmeticError("Weiss moment bound not valid")
    q0 = n0*(1-n0)
    tm = mf-9*g.interaction/4-m
    occ, trace, charge = A(), A(), A()
    update, refined = [], []
    sigma_bounds, ratio = [], 0
    for j, z in enumerate(g.z):
        (f0, c0), _ = g.rows[j]
        d, df, dc, gc, cf, cc = g.lat[j]
        kernel = A.linear(g.thermal["value"][j], coeffs[j], radii).widen(ek)
        sig = (kernel/(q0+kernel*(tm+corrections[j])))*strength
        f = h+z-sig
        delta_f, delta_c = f-f0, mc+z+C(ZERO, g.damping)-c0
        # Bound each subsequent resolvent term using the two dampings
        # independently. There is no norm estimate involving the band edge.
        r = max(up(delta_f.norm()*SCALE, f0.im.a), up(delta_c.norm()*SCALE, c0.im.a))
        if r >= U:
            raise ArithmeticError("Taylor disk for the lattice is too large")
        ratio = max(ratio, r)
        s = up(r*r, U-r)
        new = delta_f*df+delta_c*dc+(d-g.thermal["delta"][j])
        new = new.widen(up(s*d.im.radius(), SCALE))
        c = delta_f*cf+delta_c*cc+gc
        c = c.widen(up(s*gc.im.radius(), SCALE))
        if j < k:
            update.extend((new.real(), new.imag()))
            perturb = A.var(radii, 4+2*j)+A.var(radii, 5+2*j, imaginary=True)
        else:
            perturb = A(err=high[j-k])
            refined.append(min(high[j-k], new.norm()))
        delta = perturb+g.thermal["delta"][j]
        green = (f-delta).inv()
        occ += green.real()
        trace += (sig*green).real()
        charge += c.real()
        sigma_bounds.append((sig, delta_f.norm()))
    occ, trace, charge = tail_traces(g, h, mc, strength, occ*g.scale, trace*g.scale, charge*g.scale)
    errors = [n0-n, occ+ONE/2-n, 7*n*(1-n)+6*trace/g.interaction-x, 8*n-4-g.filling+16*charge]
    diag = dict(ratio=ratio, err_thermal=ek, first_sigma_radius=sigma_bounds[0][0].span,
                first_df=sigma_bounds[0][1], high_start=high[0], high_after=refined[0],
                moment_bound=160)
    return errors, update, refined, diag


def assemble(g, radii, passes=3, coeffs=None):
    if (len(radii) < 6 or len(radii) % 2 or not 1 <= passes <= 12
            or any(type(v) is not int or v <= 0 for v in radii)):
        raise ValueError("Invalid box or refinement count")
    k = (len(radii)-4)//2
    if not k < g.size or len(g.thermal["a"]) < g.size+k:
        raise ValueError("Not enough derivative data")
    n, m, x, mc, shift, mf, h, _ = params(g, radii)
    if coeffs is None:
        coeffs = kernel_coefficients(g, k)
    high = ambient_high(g, k, mc, h)
    corrections = atomic_correction(g, mf, shift)
    history = []
    for _ in range(passes):
        equations, update, high, diag = responses(g, radii, coeffs, corrections, high)
        history.append(diag)
    # At a zero D - D_min = (x-x_min(n))/42. The whole box is in one sector.
    v = n.real_interval()
    frac = 8*v-5
    if not 0 < frac.a < frac.b < SCALE:
        raise ArithmeticError("Box crosses an integer charge")
    gap = (x.real_interval()-v*(1-v)-3*frac*(1-frac)/4)/42
    return equations, update, history, gap


def auxiliary(g, radii, high, m, *, require_l2=True):
    """Weiss occupancy and aggregate L² errors for the cubic kernel differential."""
    k = (len(radii)-4)//2
    dm = positive((m-g.m).norm())
    t = g.tail
    coeff = g.thermal
    # Delta_lattice = A/z - A*(mu_c+i)/z² + O(729*200²/omega³).
    # Delta* is a rational measure with its signed first and second
    # moments checked on input. Use their difference before taking moduli.
    dmax = I.of(".0001")/g.omega+(2000+65000000*ONE/g.omega)/square(g.omega)
    rest = dmax+square(dm+dmax)/g.omega
    err2, diff2 = square(rest)*t[4], square(dm+dmax)*t[4]
    sup = dm+dmax
    val, slope, err, slopes = ZERO, ZERO, ZERO, []
    norm2 = t[2]
    for j, (w, u) in enumerate(zip(g.z, coeff["weiss"][:g.size], strict=True)):
        e = length(*radii[4+2*j:6+2*j]) if j < k else high[j-k]
        du = positive(e)
        inc = dm+du
        if inc.b > sup.b:
            sup = inc
        u2 = square(u.re)+square(u.im)
        norm2 += g.scale*u2
        # Both the causal resolvent bound and the centered disk bound apply.
        upper = w.im.inv()
        uabs = sqrt_bound(u2)
        if (uabs*inc).b < SCALE:
            upper = I(0, min(upper.b, (uabs/(1-uabs*inc)).b))
        # Remainder of 1/(z+m-Delta) in the complete low-frequency directions.
        # Unconstrained high dDelta is covered to first order too.
        rem = u2*square(inc)*upper
        if j >= k:
            rem += u2*du
        err2 += g.scale*square(rem)
        diff2 += g.scale*u2*square(inc)*square(upper)
        val += u.re
        slope -= (u*u).re
        err += rem
        if j < k:
            a = u*u*g.scale
            slopes.extend((a.re, -a.im))
    # Re G0 = m/w² + O(w^-4). Here |m-Delta|<=2, |Re Delta|<=20000/w².
    occ = A.linear(ONE/2+g.scale*val, [0, g.scale*slope, 0, 0]+slopes, radii)
    occ = (occ+m*t[2]).widen(radius(g.scale*err+24000*t[4]))
    # Parseval in x=tau/beta and convexity of -g0*: its maximum is at an endpoint.
    occ0 = ONE/2+g.scale*val+g.m*t[2]
    # The secant proof also uses ||g_*||_2 <= .33. For the value alone
    # 2||g_* g_*^#||_2 + ||g_*^2||_2 <= .75 follows from log convexity
    # and the line through the two endpoint occupations (see ipt_eta_ru).
    if ((require_l2 and (norm2/g.beta).b*10000 > 1089*SCALE) or
            (occ0-24000*t[4]).a < SCALE//4 or (occ0+24000*t[4]).b > 3*SCALE//4):
        raise ArithmeticError("Reference thermal norm bounds not valid")
    # The L1 Fourier error is <= sup |dm-dDelta| * beta/4.
    kerr = g.beta*(3*sqrt_bound(err2/g.beta)/4+(I.of("2.25")+sup*g.beta/4)*diff2/g.beta)
    return occ, radius(kerr)


def kernel_coefficients(g, k):
    """Rows for K: exact derivative in m, and Fourier response in both coordinates."""
    a, b, w = (g.thermal[s] for s in ("a", "b", "weiss"))
    squares = [(v*v, conj(v*v)) for v in w[:k]]
    out = []
    for j in range(g.size):
        slopes = [0, g.thermal["dm"][j], 0, 0]
        for i, (r, s) in enumerate(squares):
            l, h = j-i, j+i+1
            v = (a[l] if l >= 0 else conj(a[-l]))-b[h]
            u = a[h]-(b[l] if l >= 0 else conj(b[-l]))
            slopes.extend((v*r+u*s, IUNIT*(v*r-u*s)))
        out.append(slopes)
    return out


def atomic_correction(g, mf, shift):
    """Isolate A-s-z=mu_f-9U/4+R. All thermal sectors are present in R."""
    data = Family(g.beta, g.interaction, mf.real_interval(), shift.real_interval(), 27, ())
    levels, p, pairs, _ = dominant_lines(data, data.shift)
    mu_shift = data.mu-9*g.interaction/4
    corr = g.interaction*(sum((i-5)*a for i, a in enumerate(p))-ONE/4)
    mean = levels[5]+g.interaction/4+corr
    weights = [a*square(t-mean) for a, t in zip(p, levels, strict=True)]
    # ||(H_atomic_compressed+s)b|| <= ||(diag(t))b||.
    if (sum(w*square(t) for w, t in zip(weights, levels, strict=True))/sum(weights)).b > 3600*SCALE:
        raise ArithmeticError("Atomic resolvent second moment exceeds 3600")
    out = []
    for z in g.z:
        inv = [inverse(z+data.shift-e) for e in levels]
        rest = sum(p[i]*(i-5)*(i-6)*square(g.interaction)*inv[i] for i in range(8))
        left = [(i-5)*g.interaction*a for i, a in enumerate(inv)]
        right = [(i-6)*g.interaction*a for i, a in enumerate(inv)]
        diff = sum(v*(left[i]+right[j]+left[i]*right[j]) for i, j, v in pairs)
        out.append((corr+rest-(z+data.shift+mu_shift)*diff)*inverse(1+diff))
    return out
