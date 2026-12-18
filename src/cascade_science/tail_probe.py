"""Independent tests of the ultraviolet identity by moving a finite bath shell.

Energies in units of U. Tag the observed flavor and diagonalize all other
flavors by either Fock enumeration or GL(3). The exact interacting spectral
band of the self-energy is measured by a contour integral, without fitting
an inverse Green function on the real axis.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from .atomic_chain import Chain
from .three_site import _add, _extend, _fock, spectators


@dataclass(frozen=True)
class Shell:
    n: int
    beta: float
    mu: float
    radius: float
    energies: tuple
    strengths: tuple

    def __post_init__(self):
        if (type(self.n) is not int or not 2 <= self.n <= 8 or len(self.energies) != 2
                or len(self.strengths) != 2 or not np.isfinite([
                    self.beta, self.mu, self.radius, *self.energies, *self.strengths]).all()
                or self.beta <= 0 or min(self.strengths) < 0 or sum(self.strengths) <= 0
                or self.radius < 32 or any(abs(v) != self.radius and abs(v) > 2 for v in self.energies)):
            raise ValueError("Need two bath levels per component, low or +/-R, positive temperature")

    def chain(self):
        """Rotate both levels so only the first one couples to the impurity."""
        a, b = self.strengths
        x, y = self.energies
        return (np.sqrt(a+b), (a*x+b*y)/(a+b), (a*y+b*x)/(a+b), np.sqrt(a*b)*abs(x-y)/(a+b))

    def delta(self, z):
        return sum(a/(z-x) for a, x in zip(self.strengths, self.energies, strict=True))

    def limits(self, n, pair, c):
        """Return the predictions for the positive and negative moving bands."""
        j = self.n-1
        p, m = [self.radius*sum(a for a, x in zip(self.strengths, self.energies, strict=True)
                               if x == sign*self.radius) for sign in (1, -1)]
        true = p*(c+j*(n-pair))+m*j*(1-2*n+pair), m*(c+j*(n-pair))+p*j*pair
        ipt = c*(2*p+m*(1-n)/n), c*(2*m+p*n/(1-n))
        return true, ipt


def spectra(q, representation="gt"):
    """Independent Lehmann weights of f and (Q-<Q>)f; include every spectator irrep."""
    if q.n > 4 and representation == "fock":
        raise ValueError("Explicit enumeration limited to N<=4")
    tags = [_fock((k,)) for k in range(4)]
    v, e0, e1, w = q.chain()
    groups = []
    for mult, other in spectators(q.n-1, representation):
        group = []
        for tag in tags:
            s = _extend(tag, other)
            charge = s.count-q.n/2
            diag = .5*charge**2-q.mu*charge+e0*s.first+e1*s.last
            e, u = np.linalg.eigh(np.diag(diag)+v*s.a+w*s.b)
            group.append((e, u, s.count))
        groups.append((mult, other.count, group))
    dim = sum(g*sum(len(e) for e, _, _ in group) for g, _, group in groups)
    if dim != 8**q.n:
        raise ArithmeticError("Incomplete Fock space")

    zero = min(e[0] for _, _, group in groups for e, _, _ in group)
    distribution, lines = np.zeros(q.n+1), []
    for g, spectators_count, group in groups:
        weights = [g*np.exp(-q.beta*(e-zero)) for e, _, _ in group]
        for a, (_, u, counts) in zip(weights, group, strict=True):
            distribution += np.bincount(counts, u**2@a, minlength=q.n+1)
        for j, ((left, l, _), (right, r, _)) in enumerate(zip(group, group[1:])):
            prob = weights[j][:, None]+weights[j+1]
            take = prob > 0
            if not take.any():
                continue
            f = _add(j, len(spectators_count), 0)
            count = np.tile(spectators_count, len(tags[j].count))
            kernel = f.T@r
            lines.append(((right-left[:, None])[take], prob[take],
                          (l.T@kernel)[take], (l.T@(count[:, None]*kernel))[take]))
    z = distribution.sum()
    distribution /= z
    k = np.arange(q.n+1)
    n = distribution@k/q.n
    d = distribution@(k*(k-1))/(q.n*(q.n-1))
    c = (q.n-1)*(n*(1-n)+(q.n-2)*(d-n*n))
    e, prob, ordinary, comp = map(np.concatenate, zip(*lines, strict=True))
    p = prob*ordinary**2/z
    b = prob*(comp-(q.n-1)*n*ordinary)**2/z
    if (not 0 < n < 1 or c <= 0 or not np.isfinite([n, c, d]).all() or
            max(abs(p.sum()-1), abs(b.sum()-c), abs(expit(-q.beta*e)@p-n)) > 1.e-9):
        raise ArithmeticError("Failed thermal or mass sum rule")
    return n, d, c, e, p, b


def stieltjes(z, x, *masses):
    weights = np.column_stack(masses)
    out = np.zeros((len(z), len(masses)), complex)
    for start in range(0, len(x), 2048):
        j = slice(start, start+2048)
        out += (1/(z[:, None]-x[j]))@weights[j]
    return out.T


def auxiliary(q, target):
    """Discrete noninteracting impurity. Solve for its chemical potential at fixed n."""
    def spectrum(m):
        a = np.diag([-float(m), *q.energies])
        a[0, 1:] = a[1:, 0] = np.sqrt(q.strengths)
        e, vec = np.linalg.eigh(a)
        return e, vec[0]**2

    def difference(m):
        e, p = spectrum(m)
        return p@expit(-q.beta*e)-target

    m = brentq(difference, -32., 32., xtol=5.e-14)
    if abs(difference(m)) > 1.e-10:
        raise ArithmeticError("Weiss occupancy not resolved")
    x, p = spectrum(m)
    rows = []
    occ, hole = p*expit(-q.beta*x), p*expit(q.beta*x)
    for i, j, k in product(range(3), repeat=3):
        rows.append((x[i]+x[j]-x[k], occ[i]*occ[j]*hole[k]+hole[i]*hole[j]*occ[k]))
    e, w = np.array(rows).T
    return m, e, w/w.sum()


def probe(q, representation="gt", nodes=48):
    """Return R times the second moment in two circles, each of radius R/3."""
    if type(nodes) is not int or nodes < 16 or nodes % 2:
        raise ValueError("Need an even quadrature order")
    n, d, c, e, p, b = spectra(q, representation)
    m, e2, w2 = auxiliary(q, n)
    atom = Chain.build(q.beta, 1., q.mu, q.n)
    exact, predicted = q.limits(n, d, c)
    radius = q.radius
    result = dict(n=n, pair=d, c=c, mt=m, variance_ratio=c/((q.n-1)*n*(1-n)), dimension=8**q.n)
    z0 = 1j*np.array([1., 3., 17.])
    offset = (q.n-1)*(n-.5)-q.mu
    g, composite = stieltjes(z0, e, p, b)
    bare = z0-offset-q.delta(z0)
    result["eom"] = float(max(abs(g-1/bare-composite/bare**2)))
    for k, side in enumerate(("plus", "minus")):
        center = radius if k == 0 else -radius
        peaks = abs(e-center) < radius/3
        direct = radius*(b[peaks]@e[peaks]**2)
        second = radius*(w2[abs(e2-center) < radius/3]@e2[abs(e2-center) < radius/3]**2)
        sampled = []
        for size in (nodes, nodes*2):
            # Half of the circle suffices by conjugation. No real poles are sampled.
            dz = radius*np.exp(1j*(2*np.arange(size//2)+1)*np.pi/size)/3
            z = center+dz
            b0, residual = stieltjes(z, e, b, b*e**2)
            # U=1. For B=σ+σ²G we have σ=B-B²/(z-E-Δ+B).
            # Drop the two polynomial terms in z²B before the contour integration.
            scaled = residual-(z*b0)**2/(z-offset-q.delta(z)+b0)
            p0, p2 = stieltjes(z, e2, w2, w2*e2**2)
            change = atom.correction(z, m, 0.)
            ipt = c*(p2-(z*p0)**2*change/(1+change*p0))
            sampled.append(radius*np.mean((dz*np.array([residual, scaled, ipt])).real, axis=1))
        bval, val, approx = sampled[1]
        result.update({f"{side}_{name}": float(x) for name, x in dict(
            target=exact[k], ipt_target=predicted[k], direct=direct, conv=c*second, sigma=val, ipt=approx,
            error=val-exact[k], ipt_error=approx-predicted[k], quad=max(abs(sampled[0]-sampled[1])),
            residue=bval-direct).items()})
    if not np.isfinite(list(result.values())).all():
        raise ArithmeticError("Invalid ultraviolet probe")
    return result
