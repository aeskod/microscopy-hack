"""Continuous THF hexagon. The azimuthal integral of both traces is analytic."""
from functools import lru_cache

import numpy as np
from numba import njit
from scipy.special import roots_legendre


@lru_cache(maxsize=32)
def _nodes(order):
    # Dimensionless k/R. On the clipped annulus the substitution removes the cusp.
    x, w = roots_legendre(order)
    x, w = (1+x)*.5, w*.5
    alpha = (np.pi/6)*x
    apothem = np.sqrt(3)/2
    inner, outer = apothem*x, apothem/np.cos(alpha)
    area = 3*apothem
    radial = np.r_[inner, outer]
    weights = 2*np.pi/area*np.r_[w*inner*apothem, w*outer**2*np.tan(alpha)*np.pi/6]
    delta = np.r_[np.zeros_like(alpha), 3*alpha]
    # Moments of cos^(2j) on [delta, pi-delta], divided by pi.
    moments = [1-2*delta/np.pi]
    for j in range(1, 4):
        moments.append((1-.5/j)*moments[-1] - np.sin(delta)*np.cos(delta)**(2*j-1)/(j*np.pi))
    return radial, weights, np.tan(delta), np.array(moments)


def _coefficients(model, order):
    rho, weights, tangent, moments = _nodes(order)
    r = rho*(2*1.703*np.sin(np.deg2rad(model.theta)/2))
    g2 = np.exp(-(model.lam*4*np.pi/3*rho)**2)
    a = g2*(model.gamma**2+(model.prime*r)**2)
    p = 2*g2*model.gamma*model.prime*r
    d = (model.velocity*r)**2
    s = g2**2*(model.gamma**2-(model.prime*r)**2)**2
    return np.ascontiguousarray(np.vstack([weights, tangent, moments, a, s, d, -2*model.m*d*p]).T)


@njit(cache=True, error_model="numpy")
def _integral(f, c, m2, nodes):
    e, c2 = c*c-m2, c*c
    gf, gc = 0j, 0j
    for i in range(len(nodes)):
        w, t, a0, a2, a4, a6, a, s, d, b = nodes[i]
        h = (c2-d)*(c2-d)-m2*c2
        l = f*f*h+2*a*f*c*(d-e)+s*e
        z = (b*f/l)**2
        if abs(z) < 1.e-4:
            # Remainder <= a0*|z|^4/(1-|z|), relative to 1/l.
            inv = (a0+z*(a2+z*(a4+z*a6)))/l
        else:
            v = np.sqrt(1-z)
            inv = 1/(l*v)
            if t:
                inv *= (2/np.pi)*np.arctan(v/t)
        gf += w*(a0/f + (f*h-s*e/f)*inv)
        gc += w*(f*f*(4*c*(c2-d)-2*m2*c)+2*a*f*(d-e-2*c2)+2*c*s)*inv
    return .5*gf, .25*gc


@njit(cache=True, error_model="numpy")
def _trace(zf, zc, m2, nodes, cuts, thresholds):
    gf, gc = np.empty_like(zf), np.empty_like(zc)
    for j in range(len(zf)):
        y = min(zf[j].imag, zc[j].imag)
        i = 0
        while i < len(thresholds) and y >= thresholds[i]:
            i += 1
        gf[j], gc[j] = _integral(zf[j], zc[j], m2, nodes[cuts[i]:cuts[i+1]])
    return gf, gc


class Hexagon:
    """Uniform k area measure for the specific analytic Hamiltonian with t0=0.

    The reduced orders are a speed option, checked against full-order quadrature.
    Require retarded arguments. This class does not represent tabulated matrices.
    """

    def __init__(self, model, order, reduced=True):
        if (int(order) != order or order < 4 or not 0 < model.theta < 180 or
                not np.isfinite(list(vars(model).values())).all()):
            raise ValueError("Invalid order, angle or material")
        self.order = int(order)
        self.thresholds = np.array([11., 30., 90., 250.] if reduced else [], dtype=float)
        orders = [self.order]
        for k in range(len(self.thresholds)):
            orders.append(min(self.order, max(12, int(np.ceil(self.order/2**(k+1))))))
        self.cuts = np.cumsum([0]+[2*n for n in orders])
        self.nodes = np.vstack([_coefficients(model, n) for n in orders])
        self.m2 = model.m**2
        rule = self.nodes[:self.cuts[1]]
        self.area = float(rule[:, 0] @ rule[:, 2])
        self.variance = float((rule[:, 0]*rule[:, 2]) @ rule[:, 6])

    def green(self, zf, zc):
        f, c = np.asarray(zf, complex), np.asarray(zc, complex)
        if (f.ndim != 1 or f.shape != c.shape or not np.isfinite([f, c]).all()
                or np.any(f.imag <= 0) or np.any(c.imag <= 0)):
            raise ValueError("Require paired retarded arguments")
        return _trace(f, c, self.m2, self.nodes, self.cuts, self.thresholds)
