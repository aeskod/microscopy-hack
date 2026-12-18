"""Computer-assisted existence at and on either side of a local charge facet.

The exact eta dependence is in the bath of the atomic self-energy. The branch
at equality is sought as a separate system with the third variable replaced
by eta. All enclosures use scaled integers, including spectral tail bounds.
"""
from fractions import Fraction as Q
from itertools import combinations
from math import comb, prod

from .affine_disks import A, RATIO, U, scalar, up
from .coupled_bounds import (DENSITY_V, IUNIT, LOCAL_U, W, above, auxiliary,
                             kernel_coefficients, positive, radius, tail_traces)
from .ipt_box import C, I, ONE, SCALE, ZERO, exp_interval
from .ipt_exclusion import square


def exponential(x):
    """First-order form with a Lagrange remainder for a real exponent."""
    if x.y or any(b for _, b in x.d):
        raise ValueError("Only real Boltzmann exponents are supported")
    center = I(x.x*RATIO, x.x*RATIO)
    value = exp_interval(center)
    remainder = exp_interval(x.real_interval())*square(positive(x.span))/2
    return ((x-center+1)*value).widen(radius(remainder))


def jacobi(beta, u, mu, shift):
    """Enclose alpha1+s, alpha2, b2, b3 via positive minors. No shell is discarded."""
    raw = [exponential((mu-u*(k-2)/2)*(beta*(k-6)))*Q(comb(8, k), 28)
           for k in range(9)]
    p = [((8-k)*raw[k]+(k+1)*raw[k+1])/8 for k in range(8)]
    z, t = [scalar(1)], [scalar(0)]
    for k in range(1, 5):
        weights = []
        for subset in combinations(range(8), k):
            v = prod((i-j)**2 for i, j in combinations(subset, 2))
            weights.append((sum(subset)-5*k, v*prod(p[i] for i in subset)))
        z.append(sum(w for j, w in weights))
        if k <= 3:
            if z[k].real_interval().a <= 0:
                raise ArithmeticError("Vanishing atomic minor")
            t.append(sum(j*w for j, w in weights)/z[k])
    a1 = (t[2]-t[1]+Q(3, 2))*u-(mu-shift)
    a2 = (t[3]-t[2]+Q(3, 2))*u-mu
    b2 = z[3]*z[1]*square(u)/(z[2]*z[2])
    b3 = z[4]*z[2]*square(u)/(z[3]*z[3])
    if (square(a1.real_interval())+b2.real_interval()).b > 10000*SCALE:
        raise ArithmeticError("Second atomic moment bound invalid")
    return a1, a2, b2, b3


def atomic_terms(g, mu, shift, m, eta):
    """h^-1(z+i eta) - (z+i eta+m+s), including a rigorous Schur tail."""
    a1, a2, b2, b3 = jacobi(g.beta, g.interaction, mu, shift)
    inv_shift = eta*IUNIT-a2
    rest = positive(b2.norm())*positive(b3.norm())
    out = []
    for z in g.z:
        error = rest/(square(z.im)*z.im)
        out.append((-a1-m-b2/(inv_shift+z)).widen(radius(error)))
    return out


def parameters(g, radii, tag, eta):
    n = A.var(radii, 0, g.n)
    m = A.var(radii, 1, g.m)
    mc = A.var(radii, 3, g.c)
    f = 8*n-5
    frac = f.real_interval()
    if not 0 < frac.a <= frac.b < SCALE:
        raise ArithmeticError("The charge cylinder crosses an integer")
    xmin = n*(1-n)+f*(1-f)*Q(3, 4)
    if tag == "root":
        x, eta = xmin, A.var(radii, 2, eta)
        gap = ZERO
    elif tag in ("hi", "lo"):
        x, eta = A.var(radii, 2, g.x), scalar(eta)
        gap = (x-xmin).real_interval()/42
    else:
        raise ValueError("Unknown constraint")
    vf = f+1
    vc = scalar(g.filling)-vf
    shift = vc*W
    mf = mc+vf*W+vc*(DENSITY_V-W)
    h = mf-vf*(7*g.interaction/8)
    strength = x*square(g.interaction)
    band = eta.real_interval()
    if not (g.interaction == LOCAL_U and g.filling == I.of("1.8")
            and 0 <= band.a <= band.b <= SCALE//4
            and (tag != "root" or 0 < band.a and band.b < SCALE//4)
            and strength.real_interval().a > 0 and strength.norm() <= 1400*U
            and h.norm() <= 11*U and mc.norm() <= 15*U and m.norm() <= U and (mc-g.c).norm()*10 <= U):
        raise ArithmeticError("Box exceeds the uniform constants")
    return (n, m, x, mc, shift, mf, h, strength, eta), gap


def high_start(g, k, mc, h):
    upper = []
    for j in range(k, g.size):
        w = g.z[j].im
        df = above(positive(h.span))+2800*ONE/w
        err = (positive(mc.span)+square(79*ONE/w)*df)*729/square(w)
        upper.append(g.residual[j]+radius(err))
    return upper


def responses(g, radii, inputs, coeffs, terms, high):
    """Affine equations including an independent upper bound on Phi_5."""
    k = (len(radii)-4)//2
    n, m, x, mc, shift, mf, h, strength, eta = inputs
    n0, ek = auxiliary(g, radii, high, m, require_l2=False)
    if n0.real_interval().a*100 < 68*SCALE or n0.real_interval().b*100 > 72*SCALE:
        raise ArithmeticError("Auxiliary moment bound invalid")
    q0 = n0*(1-n0)
    occ, trace, charge, triple = A(), A(), A(), A()
    update, refined = [], []
    ratio = 0
    for j, z in enumerate(g.z):
        (f0, c0), _ = g.rows[j]
        d, df, dc, gc, cf, cc = g.lat[j]
        kernel = A.linear(g.thermal["value"][j], coeffs[j], radii).widen(ek)
        sig = (kernel/(q0+kernel*terms[j]))*strength
        f = h+z-sig
        delta_f, delta_c = f-f0, mc+z+C(ZERO, g.damping)-c0
        r = max(up(delta_f.norm()*SCALE, f0.im.a), up(delta_c.norm()*SCALE, c0.im.a))
        if r >= U:
            raise ArithmeticError("Lattice Taylor disk too large")
        ratio = max(ratio, r)
        s = up(r*r, U-r)
        new = delta_f*df+delta_c*dc+(d-g.thermal["delta"][j])
        new = new.widen(up(s*d.im.radius(), SCALE))
        c = (delta_f*cf+delta_c*cc+gc).widen(up(s*gc.im.radius(), SCALE))
        if j < k:
            update.extend((new.real(), new.imag()))
            perturb = A.var(radii, 4+2*j)+A.var(radii, 5+2*j, imaginary=True)
        else:
            perturb = A(err=high[j-k])
            refined.append(min(high[j-k], new.norm()))
        green = (f-perturb-g.thermal["delta"][j]).inv()
        sg = sig*green
        occ += green.real()
        trace += sg.real()
        triple += (sig*(1+sg)).real()
        charge += c.real()

    # Re G: 250000 -> 420000, normalized Re BG: [0,35000] -> [0,55000].
    occ, trace, charge = tail_traces(g, h, mc, strength, occ*g.scale, trace*g.scale, charge*g.scale)
    occ = occ.widen(radius(170000*g.tail[4]))
    trace += strength*I(0, (20000*g.tail[4]).b)
    t = trace/g.interaction
    errors = [n0-n, occ+ONE/2-n, 7*n*(1-n)+6*t-x, 8*n-4-g.filling+16*charge]
    y = 7*n-5
    phi = x/2+triple*(g.scale/square(g.interaction))+(2*y+1)*t+y*(y+1)*n
    tail = positive(x.norm())*(200*g.tail[2]+1400*g.tail[3])
    phi = phi.widen(radius(tail)).real_interval()
    diag = dict(ratio=ratio, err_thermal=ek, high_start=high[0], high_after=refined[0],
                phi=[phi.a, phi.b], phi_tail=tail.b)
    return errors, update, refined, diag


def assemble(g, radii, tag, eta, passes=3, coeffs=None):
    if (len(radii) < 6 or len(radii) % 2 or not 1 <= passes <= 12
            or any(type(v) is not int or v <= 0 for v in radii)):
        raise ValueError("Invalid box or refinement count")
    k = (len(radii)-4)//2
    if not k < g.size or len(g.thermal["a"]) < g.size+k:
        raise ValueError("Not enough derivative data")
    inputs, gap = parameters(g, radii, tag, eta)
    n, m, x, mc, shift, mf, h, strength, eta = inputs
    if coeffs is None:
        coeffs = kernel_coefficients(g, k)
    high = high_start(g, k, mc, h)
    terms = atomic_terms(g, mf+shift, shift, m, eta)
    history = []
    for _ in range(passes):
        equations, update, high, diag = responses(g, radii, inputs, coeffs, terms, high)
        history.append(diag)
    intervals = dict(eta=eta.real_interval(), gap=gap, phi=I(*diag["phi"]), mu=(mf+shift).real_interval(),
                     nf=n.real_interval(), mu_c=mc.real_interval(), mt=m.real_interval(), x=x.real_interval())
    return equations, update, history, intervals
