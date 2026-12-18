"""Cross-check the exact current identity by two distinct SU(8) Fock traces."""
from math import comb

import numpy as np

from .charge_trace import exact, observables
from .ipt_reference import atom
from .two_site import auxiliary, finite_ipt


def thermal_operators(beta, u, mu, bath, v):
    """Charge, hopping and current squares. All eight flavors on the same footing."""
    if not np.isfinite([beta, u, mu, bath, v]).all() or beta <= 0:
        raise ValueError("Choose finite couplings and positive beta")
    # Each sector fixes the total number on each (impurity, bath) pair.
    # The number-one pairs hop. A joint lowering of the reference energy
    # across sectors keeps the Gibbs weights bounded.
    sectors = []
    for k in range(9):
        length = 2**k
        states = np.arange(length)
        m = np.array([i.bit_count() for i in range(length)])
        kinetic = np.zeros((length, length))
        for j in range(k):
            kinetic[states, states ^ (1 << j)] = v
        current = (m[:, None]-m)*kinetic  # i times a Hermitian matrix
        for both in range(9-k):
            z = m+both-4.
            diag = u*z*z/2-mu*z+bath*(k-m+both)
            levels, vec = np.linalg.eigh(kinetic+np.diag(diag))
            mult = comb(8, k)*comb(8-k, both)
            edge = .5*(z[:, None]+z)
            t2 = np.sum((kinetic@vec)**2, axis=0)
            j2 = np.sum((current@vec)**2, axis=0)
            # T, Z T, Z² T where Z is the centered charge of the other flavors.
            terms = [np.sum(vec*((kinetic*edge**power)@vec), axis=0)/8 for power in range(3)]
            sectors.append((mult, levels, (vec*vec).T, (m+both), np.array([t2, j2]+terms)))
    if sum(m*len(e) for m, e, *_ in sectors) != 65536:
        raise ArithmeticError("Missing sector")
    minimum = min(e[0] for _, e, *_ in sectors)
    distribution, partial = np.zeros(9), np.zeros(5)
    for mult, levels, density, counts, terms in sectors:
        prob = mult*np.exp(-beta*(levels-minimum))
        distribution += np.bincount(counts, prob@density, minlength=9)
        partial += terms@prob
    norm = distribution.sum()
    return distribution/norm, partial/norm


def centered(distribution, n, power):
    m = np.arange(9)
    return distribution@((1-m/8)*(m-7*n)**power+(m/8)*(m-1-7*n)**power)


def ph_bound(u, v, c, b):
    """Necessary lower bound on M₂(S/U²) for the PH impurity."""
    delta = c-.25
    if delta < 0 or (delta == 0 and b != 0):
        raise ValueError("Inconsistent PH charge or hopping")
    term = 9*b*b/delta if delta > 0 else 0.
    return u*u*delta*(2-delta)+c*v*v+6*u*b-4*u*abs(v)*delta+8*b*b+term


def compare(beta, u, mu, bath, v):
    """Compare the norm of the commutator to the second moment of the explicit lines."""
    if u < 0:
        raise ValueError("Repulsive or free cases only")
    p, (tt, yy, t, zt, z2t) = thermal_operators(beta, u, mu, bath, v)
    ref = exact(beta, u, mu, bath, v)
    stats = observables(p)
    n = stats["n"]
    h = 7*(n-.5)
    e = u*h-mu
    c, m3, m4 = (centered(p, n, power) for power in (2, 3, 4))
    onsite = (e*e+v*v)*c+2*e*u*m3+u*u*(m4-c*c)
    cross = 2*e*zt+4*u*(z2t-h*zt-1.75*t)
    current = .75*yy+tt/8
    spectral = ref.composite@(ref.energy**2)-(u*c)**2
    residual = spectral-(onsite+cross+current)
    var = (np.arange(9)-8*n)**2@p
    if (abs(residual) > 1.e-7 or max(abs(p-ref.charge)) > 1.e-10
            or max(abs(t-ref.hopping), abs(zt-ref.weighted_hopping)) > 1.e-9
            or min(4*var*yy-64*t*t, tt-64*t*t) < -1.e-7):
        raise ArithmeticError("Failed spectral identity or charge uncertainty")
    result = dict(n=n, c=c, b=-t, h1=zt, h2=z2t, current2=yy, hopping2=tt,
                  charge_variance=var, onsite=onsite, cross=cross, current=current,
                  spectral=spectral, residual=residual, lower=None, ipt=None,
                  ipt_lower=None, kernel_error=None)
    if bath == mu == 0:
        lower = ph_bound(u, v, c, -t)
        if lower > spectral+1.e-7:
            raise ArithmeticError("Exact impurity violates the proposed bound")
        result["lower"] = lower
        if u > 0 and v > 0:
            pred = finite_ipt(8, beta, u, v)
            cp = pred.mass/u**2
            bp = -v*pred.mixing/8
            aux = auxiliary(8, beta, u, v)
            second = cp*(aux[0]@aux[0])
            poles, lw = atom(beta, u, 0.)
            weights = np.exp(lw)
            mu2 = weights@(poles**2)
            atomic = weights@(poles**4)/mu2-mu2
            value = cp*(v*v*(3+6*np.tanh(beta*v/2)**2)+atomic)
            if abs(value-second) > 1.e-7:
                raise ArithmeticError("Incorrect IPT moment")
            result.update(ipt=second, ipt_lower=ph_bound(u, v, cp, bp), kernel_error=value-second)
    return result
