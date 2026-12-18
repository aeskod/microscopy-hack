"""Independent explicit Fock traces for the charge and composite-fermion tests.

One bath orbital per flavor. No irreducible-spin decomposition. Equivalent
configurations of the seven spectator flavors have a binomial multiplicity.
"""
from dataclasses import dataclass
from math import comb

import numpy as np
from scipy.special import expit


@dataclass(frozen=True)
class Direct:
    charge: np.ndarray
    hopping: float
    weighted_hopping: float
    energy: np.ndarray
    weight: np.ndarray
    cross: np.ndarray
    composite: np.ndarray

    def traces(self, z):
        z = np.atleast_1d(np.asarray(z, dtype=complex))
        if z.ndim != 1:
            raise ValueError("Expected vector of complex frequencies")
        result = [np.zeros_like(z) for _ in range(3)]
        for off in range(0, len(self.energy), 2048):
            sel = slice(off, off+2048)
            terms = 1/(z[:, None]-self.energy[sel])
            for j, arr in enumerate((self.weight, self.cross, self.composite)):
                result[j] += terms @ arr[sel]
        return result


def _basis(k, two, u, mu, bath, hybrid):
    # Each spectator of charge one is either on f (one bit) or on b (zero).
    size = 2**k
    states = np.arange(size)
    others = np.array([i.bit_count() for i in range(size)])+two
    off = np.zeros((size, size))
    for j in range(k):
        off[states, states ^ (1 << j)] = hybrid

    def matrix(nf, nb):
        diagonal = u*.5*(others+nf-4)**2-mu*(others+nf-4)+bath*(2*two+k-others+nb)
        return off+np.diag(diagonal)

    hop = np.eye(size)*hybrid
    shared = np.block([[matrix(0, 1), hop], [hop, matrix(1, 0)]])
    return [(*np.linalg.eigh(h), counts) for h, counts in
            ((matrix(0, 0), others), (shared, np.r_[others, others+1]), (matrix(1, 1), others+1))]


def exact(beta, u, mu, bath, hybrid):
    if beta <= 0 or not np.isfinite([beta, u, mu, bath, hybrid]).all():
        raise ValueError("Choose finite parameters and positive beta")
    blocks = []
    for k in range(8):
        for two in range(8-k):
            mult = comb(7, k)*comb(7-k, two)
            blocks.append((mult, _basis(k, two, u, mu, bath, hybrid)))
    if sum(mult*sum(len(b[0]) for b in bs) for mult, bs in blocks) != 2**16:
        raise ArithmeticError("Incomplete Fock basis")
    minimum = min(b[0][0] for _, bs in blocks for b in bs)
    count = np.zeros(9)
    hopping = weighted = 0.
    transitions = []
    for mult, bs in blocks:
        prob = [mult*np.exp(-beta*(b[0]-minimum)) for b in bs]
        for (_, vec, q), p in zip(bs, prob, strict=True):
            count += np.bincount(q, (vec*vec)@p, minlength=9)
        b, f = np.split(bs[1][1], 2)
        others = bs[0][2]
        amplitudes = 2*hybrid*((f*b)@prob[1])
        hopping += amplitudes.sum()
        weighted += (others-3.5)@amplitudes
        for j, (left, right) in enumerate(((f, bs[0][1]), (bs[2][1], b))):
            d = bs[j+1][0][:, None]-bs[j][0]
            w = prob[j+1][:, None]+prob[j]
            keep = w > 0
            transitions.append((d[keep], w[keep], (left.T@right)[keep], (left.T@(others[:, None]*right))[keep]))
    z = count.sum()
    avg = np.arange(9)@count/(8*z)
    d, w, ordinary, raw = map(np.concatenate, zip(*transitions, strict=True))
    centered = raw-7*avg*ordinary
    return Direct(count/z, hopping/z, weighted/z, d, w*ordinary**2/z, w*ordinary*centered/z, w*centered**2/z)


def observables(charge):
    """All linear observables and centered combinations for a shell distribution."""
    p = np.asarray(charge)
    if (p.shape[-1] != 9 or np.any(p < 0) or not np.isfinite(p).all()
            or np.max(abs(p.sum(axis=-1)-1)) > 1.e-9):
        raise ValueError("Expected normalized, nonnegative charge distribution")
    m = np.arange(9, dtype=float)
    n, pair, triple = p@(m/8), p@(m*(m-1)/56), p@(m*(m-1)*(m-2)/336)
    t = 7*(pair-n*n)
    mass = 7*n*(1-n)+6*t
    second = 7*pair+42*triple-98*n*pair+49*n**3
    third = 7*n+126*pair+210*triple-21*n*(7*n+42*pair)+686*n**3
    result = dict(n=n, D=pair, triple=triple, t=t, mass=mass, r=second-mass/2, skew=third)
    for j in range(8):
        poly = (m-j)*(m-j-1)
        if j:
            result["P"+str(j)] = p@(m*poly/8)
        if j < 7:
            result["H"+str(j)] = p@((8-m)*poly/8)
    return result


def validate(ref, beta, u, mu, bath, hybrid):
    """Compare the double equation of motion and the next moment to explicit traces."""
    o = observables(ref.charge)
    level = u*(7*o["n"]-3.5)-mu
    z = 1j*(2*np.arange(16)+1)*np.pi/beta
    g, cross, both = ref.traces(z)
    s = z-level-hybrid**2/(z-bath)-1/g
    occ = expit(-beta*ref.energy)
    predicted = level*o["mass"]+u*o["skew"]+ref.weighted_hopping
    expected = level**3+2*level*(hybrid**2+u**2*o["mass"])+bath*hybrid**2+u**2*predicted
    errors = dict(sum_g=ref.weight.sum()-1, sum_f=ref.cross.sum(), sum_b=ref.composite.sum()-o["mass"],
                  n=ref.weight@occ-o["n"], t=ref.cross@occ-o["t"], r=ref.composite@(occ-.5)-o["r"],
                  cross=max(abs(cross-s*g/u)), both=max(abs(both-(s+s*s*g)/u**2)),
                  first=ref.composite@ref.energy-predicted,
                  green3=(ref.weight@(ref.energy**3)-expected)/u**2)
    if max(map(abs, errors.values())) > 5.e-8:
        raise ArithmeticError(f"Failed direct trace identity {errors}")
    return o, predicted, errors
