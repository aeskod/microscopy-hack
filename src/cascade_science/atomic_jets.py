"""Uniform differential of the atomic remainder on the positive imaginary axis.

The ratio is divided by the two main-pole factors analytically. No small
thermal sector is discarded. The independent inputs are q=mu_f+s and U.
"""
from math import comb

from .ipt_box import C, I, ONE, ZERO, exp_interval
from .ipt_exclusion import inverse


def correction_derivative(beta, q, u, dq, du):
    """Enclose R and its directional derivative for all omega >= 0."""
    raw, draw = [], []
    for k in range(9):
        b = comb(8, k)*exp_interval(-beta*(k-6)*(u*(k-2)/2-q))
        raw.append(b)
        draw.append(beta*(k-6)*(dq-du*(k-2)/2)*b)
    charge = [b/sum(raw) for b in raw]
    dcharge = [(t-v*sum(draw))/sum(raw) for v, t in zip(charge, draw, strict=True)]

    def levels(a):
        return [((8-j)*a[j]+(j+1)*a[j+1])/8 for j in range(8)]

    p, dp = levels(charge), levels(dcharge)
    pairs = {}
    for i in range(8):
        for j in range(i+1, 8):
            pairs[i, j] = ((j-i)**2*p[i]*p[j], (j-i)**2*(p[i]*dp[j]+dp[i]*p[j]))
    v, dv = (sum(row) for row in zip(*pairs.values()))
    if v.a <= 0:
        raise ArithmeticError("Degenerate reference variance")

    def e0(a):
        return 7*sum((k-6)*b for k, b in enumerate(a))/8

    numerator = C(u*e0(charge))
    dn = C(du*e0(charge)+u*e0(dcharge))
    denom, dd = C(ONE), C(ZERO)
    # t_i=U/d_i, h_i=(z+q-9U/4)/d_i. For any omega >= 0 the
    # unscaled reciprocal lies on a semicircle of diameter [0,1/d_i(0)].
    t, dt, h, dh = {}, {}, {}, {}
    for i in (0, 1, 2, 3, 4, 7):
        re = (q-u*(2*i-7)/2).inv()
        r = C(I(min(0, re.a), max(0, re.b)), I(-((re.radius()+1)//2), 0))
        t[i] = r*u
        dt[i] = r*du-r*r*(u*(dq-du*(2*i-7)/2))
        h[i] = 1+t[i]*(I.of(4*i-23)/4)
        dh[i] = dt[i]*(I.of(4*i-23)/4)
        scale = (i-5)*(i-6)
        numerator += t[i]*(u*p[i]*scale)
        dn += (dt[i]*(u*p[i])+t[i]*(du*p[i]+u*dp[i]))*scale

    for (i, j), (w, dw) in pairs.items():
        if (i, j) == (5, 6):
            continue
        rho = w/v
        drho = (dw-rho*dv)/v
        # E = d5*d6/(di*dj)-1. Bound E and H*E without ever enclosing z.
        if i in (5, 6) or j in (5, 6):
            k, other = (j, 11-i) if i in (5, 6) else (i, 11-j)
            a = k-other
            e, de = t[k]*a, dt[k]*a
            he, dhe = h[k]*(a*u), (dh[k]*u+h[k]*du)*a
        else:
            a, b = i-5, j-6
            left, right = 1+t[i]*a, 1+t[j]*b
            e, de = left*right-1, dt[i]*a*right+left*dt[j]*b
            factor = h[i]*a*right+h[j]*b
            he = factor*u
            dhe = factor*du+(dh[i]*a*right+h[i]*a*dt[j]*b+dh[j]*b)*u
        denom += e*rho
        dd += e*drho+de*rho
        numerator -= he*rho
        dn -= he*drho+dhe*rho
    inv = inverse(denom)
    result = numerator*inv
    return result, (dn-result*dd)*inv


def magnitude(z):
    """L1 majorant for a rectangular interval, in meV units."""
    return I(0, z.re.radius()+z.im.radius())


def bounds(beta, q, u):
    r, a = correction_derivative(beta, q, u, ONE, ZERO)
    _, b = correction_derivative(beta, q, u, ZERO, ONE)
    return magnitude(r), magnitude(a), magnitude(b)
