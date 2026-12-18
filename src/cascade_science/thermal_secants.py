"""First variations of the thermal kernel along chords of positive baths.

Derivatives with respect to the chord are denoted by a dot. Time derivatives
are in physical tau, on [0,beta]. All returned norms are interval upper bounds.
"""
from dataclasses import dataclass

from .affine_disks import A, length
from .coupled_bounds import positive, radius
from .ipt_box import C, I, ONE, SCALE, ZERO, symmetric
from .ipt_exclusion import square
from .thermal_jets import _hermitian, _hermitian_odd, shrink
from .thermal_polynomial import UNIT, _mult, sqrt_bound


def bath_response(g, k, axis):
    """Thermal response to dDelta = D_f dh or D_c dc above the explicit box."""
    if axis not in (1, 2):
        raise ValueError("Unknown lattice direction")
    n = g.size
    terms = [C(ZERO)]*k
    for i in range(k, n):
        u = g.thermal["weiss"][i]
        terms.append(u*u*g.lat[i][axis])
    limit = min(len(g.thermal["a"]), len(g.thermal["b"]), 2*n)
    if limit < n:
        raise ValueError("Insufficient kernel data")
    # Truncate the even Fourier factors only. Missing positive and negative
    # modes are controlled by total variation, not interpreted as actual zero.
    def padded(name):
        return _hermitian(g.thermal[name][:limit]+[C(ZERO)]*(2*n-limit))

    deriv, error = zip(*(shrink(v) for v in _hermitian_odd(terms)))
    a, ea = zip(*(shrink(v) for v in padded("a")))
    b, eb = zip(*(shrink(v) for v in padded("b")))
    e1, e2 = I(0, sum(error)), I(0, max(ea)+max(eb))
    scale = SCALE//UNIT
    s = I(0, sum(abs(r)+abs(i) for r, i in deriv)*scale)
    t = I(0, max(abs(r)+abs(i) for r, i in a+b)*scale)
    rest = e2*s+(2*t+e2)*e1
    one = _mult(list(deriv), list(a))
    two = _mult(list(reversed(deriv)), list(b))
    slopes, tail = [], [0]*(n+1)
    for i in reversed(range(n)):
        tail[i] = tail[i+1]+terms[i].re.radius()+terms[i].im.radius()
    norm = SCALE//(UNIT*UNIT)
    for j in range(n):
        pos = j+n+2*n-1
        (p, q), (r, v) = one[pos], two[pos]
        # No missing coefficient for j-i. For j+i+1 >= limit use
        # |a|+|b| <= 3/limit times the sum of positive-direction weights.
        err = symmetric(rest+3*I(0, tail[min(n, limit-j-1)])/limit)
        x, y = (p-r)*norm, (q-v)*norm
        slopes.append(C(I(x, x)+err, I(y, y)+err))
    return sum((v*g.scale for v in terms), C(ZERO)).re, slopes


@dataclass(frozen=True)
class Variation:
    occupancy: A
    kernel_error: int
    kernel_norm: I
    first: I
    second: I


def variation(g, box, high, radii, high_direction, residual=None):
    """Dot K on the explicit grid, plus bounds for dot(K/q) above the cutoff."""
    k = (len(box)-4)//2
    if len(radii) != len(box)+2 or len(high) != g.size-k or high_direction <= 0:
        raise ValueError("Invalid variation dimensions")
    t, w0, b = g.tail, g.omega, g.beta
    mbox, rm = positive(box[1]), positive(radii[1])
    H = positive(high_direction)
    dbath = I.of(".0001")/w0+(2000+65000000*ONE/w0)/square(w0)
    area = mbox+dbath
    direction = rm+H/square(w0)
    # L² norms squared on (0,beta), with the unsummed part bounded first.
    change2 = square(area)*t[4]
    diff2 = square(2*area*rm+H/w0)*t[6]
    r0 = square(direction)*t[4]
    r1 = square(direction)*t[2]
    r2 = square(2*(1+729*ONE/w0)*rm+H/w0)*t[2]
    rmax = direction*t[2]
    # d(Re G0) = dm/w² + error, since |m-Delta|<2 above w0.
    occ_error = 4*rm*t[3]+H*t[4]
    slopes = [0, t[2], 0, 0]
    for j, (z, u) in enumerate(zip(g.z, g.thermal["weiss"][:g.size], strict=True)):
        w = z.im
        if j < k:
            d = positive(length(*box[4+2*j:6+2*j]))
            v = positive(length(*radii[4+2*j:6+2*j]))
        else:
            d, v = positive(high[j-k]), H/square(w)
        area, direction = mbox+d, rm+v
        abs2 = square(u.re)+square(u.im)
        ua = sqrt_bound(abs2)
        ub = w.inv()
        if (ua*area).b < SCALE:
            ub = I(0, min(ub.b, (ua/(1-ua*area)).b))
        ub2 = square(ub)
        dg = ub*ua*area
        change2 += g.scale*square(dg)
        # G0² times the direction. Modes with j>=k omit dDelta in the
        # finite linear part. Bound those contributions by actual |G0|².
        error = (ub+ua)*dg*direction
        if j >= k and residual is None:
            error = (ub+ua)*dg*rm
            error += ub2*v
        elif j >= k:
            error += abs2*positive(residual[j-k])
        occ_error += g.scale*error
        diff2 += g.scale*square(error)
        r = ub2*direction
        r0 += g.scale*square(r)
        r1 += g.scale*square(w*r)
        # hat(dot g'') = dm+z² dot G0. The cancellation is essential.
        factor = I(0, min(2*SCALE, (2*(1+729*ONE/w)/w).b))
        r2 += g.scale*square(factor*rm+square(w)*ub2*v)
        rmax += g.scale*r
        coeff = u*u*g.scale
        slopes[1] -= coeff.re
        if j < k:
            slopes.extend((coeff.re, -coeff.im))

    slopes.extend([0, 0])
    dn = A.linear(0, slopes, radii).widen(radius(occ_error))
    r0, r1, r2 = map(sqrt_bound, (r0, r1, r2))
    # The base and moving time functions have sup norm <= 3/4. Use
    # Cauchy-Schwarz for products of two variations, not a coordinate bound.
    v = I.of(".75")
    # The reference L2 norm is checked in auxiliary. For the first
    # variation term this is tighter than using three sup norms.
    ek = 3*v*I.of(".33")*sqrt_bound(b*diff2)+6*v*sqrt_bound(change2)*r0
    rms = 3*square(v)*sqrt_bound(diff2)+6*v*sqrt_bound(change2)*rmax

    # Write P=K/q. The derivative of its time kernel has opposite endpoint
    # values. Integrating by parts twice gives dot P=(p1dot+hat(a''))/z².
    # |g'|<=sqrt(second moment)<28, |g''|<=730 for every admitted positive bath.
    q = I.of(".195")
    dq = positive(dn.norm())*I.of(".45")
    rprime = rm/2+sqrt_bound(b/4)*r2
    first = 2*((6*v*28*rmax+3*square(v)*rprime)/q+dq*3*square(v)*28/square(q))
    chi2 = 3*square(v)*r2+12*v*28*r1+6*(v*730+28**2)*r0
    second = chi2/q+dq*sqrt_bound(b)*(3*square(v)*730+6*v*28**2)/square(q)
    return Variation(dn, radius(ek), rms, first, second)
