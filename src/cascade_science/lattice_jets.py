"""Certified Taylor coefficients of two orbital resolvents of the continuous hexagon."""
from .hexagon_bounds import MASS, nodes, plan
from .ipt_box import C, I, SCALE, ZERO, symmetric
from .ipt_exclusion import inverse, square


def kernel(f, c, a, b, d, ang):
    """First and second derivatives of log(det(k)det(-k)) with trace normalizations."""
    m2, f2, c2 = square(MASS), f*f, c*c
    e = c2-m2
    h = (c2-d)*(c2-d)-m2*c2
    hc = 4*c*(c2-d)-2*c*m2
    hcc = 12*c2-4*d-2*m2
    l = f2*h+2*a*f*c*(d-e)+b*e
    lf = 2*f*h+2*a*c*(d-e)
    lc = f2*hc+2*a*f*(d-e-2*c2)+2*b*c
    lfc = 2*f*hc+2*a*(d-e-2*c2)
    lcc = f2*hcc-12*a*f*c+2*b
    two_det = 2*(l*l-f2*ang)
    power = max(two_det.re.radius(), two_det.im.radius()).bit_length()-SCALE.bit_length()
    if power >= SCALE.bit_length():
        raise ArithmeticError("Unresolvable scale in determinant")
    unit = SCALE >> max(0, power)
    scale = I(unit, unit)
    norm = inverse(two_det*scale)

    def ratio(v):
        return (v*scale)*norm

    gf = ratio(l*lf-f*ang)
    gc = ratio(l*lc)*I.of("0.5")
    ff = ratio(lf*lf+2*l*h-ang)-4*gf*gf
    fc = ratio(lf*lc+l*lfc)-8*gf*gc
    cc = ratio(lc*lc+l*lcc)*I.of("0.5")-8*gc*gc
    return gf, gc, ff, fc, cc


def jets(inputs, orders):
    acc = [[C(ZERO)]*5 for _ in inputs]
    for w, a, b, d, ang in nodes(*orders):
        for j, (f, c) in enumerate(inputs):
            values = kernel(f, c, a, b, d, ang)
            for k, v in enumerate(values):
                acc[j][k] += w*v
    out = []
    for (f, c), sums in zip(inputs, acc, strict=True):
        dims, err = plan(f, c)
        if any(n < k for n, k in zip(orders, dims, strict=True)):
            raise ArithmeticError("Insufficient quadrature")
        y = min(f.im.a, c.im.a)//SCALE
        # Resolvent differentiation costs at most one additional factor 8/y.
        v, u = symmetric(err), symmetric(8*err/y)
        values = [p+C(e, e) for p, e in zip(sums, (v, v, u, u, u), strict=True)]
        out.append(values)
    return out
