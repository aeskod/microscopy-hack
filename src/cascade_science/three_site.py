"""Exact SU(N) impurity for two symmetric bath levels per flavor.

H/U = (M-N/2)^2/2 + t A + t² D B, where A hops f <-> b0 and B hops
b0 <-> b1. Equivalently the bath orbitals have energies +/- D t²
and both couple to f with amplitude t/sqrt(2). beta*U=xi/t².

Spectators transform as gl(3) irreps. For tests one may instead enumerate
the fermionic Fock basis. The projected calculation never diagonalizes H.
"""
from dataclasses import dataclass
from itertools import product
from math import comb, prod, sqrt

import numpy as np


@dataclass(frozen=True)
class Sector:
    count: np.ndarray  # number of f particles
    a: np.ndarray  # f -- b0
    b: np.ndarray  # b0 -- b1
    first: np.ndarray  # number of particles on b0
    last: np.ndarray  # number of particles on b1


def _fock(q):
    """Group the orbitals by flavor. Neighbor hopping has a positive matrix element."""
    basis = list(product(*[[j for j in range(8) if j.bit_count() == k] for k in q]))
    index = {v: i for i, v in enumerate(basis)}
    a = np.zeros((len(basis), len(basis)))
    b = np.zeros_like(a)
    count = np.array([sum(j & 1 for j in row) for row in basis])
    for r, row in enumerate(basis):
        for i, state in enumerate(row):
            for shift, hopping in enumerate((a, b)):
                if (state >> shift) & 3 in (1, 2):
                    vec = row[:i]+(state ^ (3 << shift),)+row[i+1:]
                    hopping[index[vec], r] = 1.
    first = np.array([sum((j >> 1) & 1 for j in row) for row in basis])
    return Sector(count, a, b, first, sum(q)-count-first)


def _dimension(lam):
    """Weyl dimension of a polynomial representation, exact integer."""
    factors = [(lam[i]-lam[j]+j-i, j-i) for j in range(len(lam)) for i in range(j)]
    top = prod(x for x, _ in factors)
    bot = prod(x for _, x in factors)
    if top % bot:
        raise ArithmeticError("Nonintegral dimension")
    return top//bot


def _gt(a, b, c):
    """Orthonormal Gelfand-Tsetlin generators for highest weight a >= b >= c."""
    rows = [(p, q, z) for p in range(b, a+1) for q in range(c, b+1) for z in range(q, p+1)]
    index = {row: i for i, row in enumerate(rows)}
    if len(rows) != _dimension((a, b, c)):
        raise ArithmeticError("Missing interlacing patterns")
    e12 = np.zeros((len(rows), len(rows)))
    e23 = np.zeros_like(e12)
    for i, (p, q, z) in enumerate(rows):
        if z < p:
            e12[index[p, q, z+1], i] = sqrt((p-z)*(z-q+1))
        if p < a:
            f = (a-p)*(p-b+1)*(p-c+2)*(p-z+1)
            e23[index[p+1, q, z], i] = sqrt(f/((p-q+1)*(p-q+2)))
        if q < b and q < z:
            f = (a-q+1)*(b-q)*(q-c+1)*(z-q)
            e23[index[p, q+1, z], i] = sqrt(f/((p-q)*(p-q+1)))
    count = np.array([z for _, _, z in rows])
    first = np.array([p+q-z for p, q, z in rows])
    return Sector(count, e12+e12.T, e23+e23.T, first, a+b+c-count-first)


def spectators(number, representation):
    if representation == "fock":
        for q in product(range(4), repeat=number):
            yield 1, _fock(q)
    elif representation == "gt":
        for a in range(number+1):
            for b in range(a+1):
                for c in range(b+1):
                    transpose = (3,)*c+(2,)*(b-c)+(1,)*(a-b)+(0,)*(number-a)
                    yield _dimension(transpose), _gt(a, b, c)
    else:
        raise ValueError("Specify gt or fock")


def _extend(tag, other):
    eye = np.eye(len(other.count))
    q = np.eye(len(tag.count))
    return Sector((tag.count[:, None]+other.count).ravel(),
                  np.kron(tag.a, eye)+np.kron(q, other.a),
                  np.kron(tag.b, eye)+np.kron(q, other.b),
                  (tag.first[:, None]+other.first).ravel(),
                  (tag.last[:, None]+other.last).ravel())


def _add(k, number, orbital):
    """Add one tagged particle. Modes of the tagged flavor come first."""
    initial = [i for i in range(8) if i.bit_count() == k]
    final = [i for i in range(8) if i.bit_count() == k+1]
    v = np.zeros((len(final), len(initial)))
    bit = 1 << orbital
    for i, occ in enumerate(initial):
        if not occ & bit:
            v[final.index(occ | bit), i] = (-1)**((occ & (bit-1)).bit_count())
    return np.kron(v, np.eye(number))


@dataclass(frozen=True)
class _Block:
    energy: np.ndarray
    vectors: np.ndarray
    charge: np.ndarray
    mixing: np.ndarray
    a: np.ndarray
    nf: np.ndarray


def _block(s, n, width, t, fields):
    x = .5*(s.count-n//2)**2
    if t is None:
        # Project on M=N/2 before forming the second-order effective Hamiltonian.
        keep = np.flatnonzero(x == 0)
        b = s.b[np.ix_(keep, keep)]
        kappa = 2*s.a[keep] @ s.a[keep].T
        e, u = np.linalg.eigh(width*b-kappa)
        charge = np.sum(u*(kappa @ u), axis=0)
        mixing = -2*charge
        vec = np.zeros((len(x), len(e)))
        vec[keep] = u
    else:
        mu, e0, e1 = fields
        diag = x-mu*(s.count-n/2)+e0*s.first+e1*s.last
        e, vec = np.linalg.eigh(np.diag(diag)+t*s.a+t*t*width*s.b)
        charge = x @ vec**2
        mixing = np.sum(vec*(s.a @ vec), axis=0)
    return _Block(e, vec, charge, mixing, s.a, s.count @ vec**2/n)


@dataclass(frozen=True)
class Spectrum:
    n: int
    width: float
    xi: float
    t: float | None
    x: float  # X, or lim X/r for effective theory
    y: float  # Y, or lim Y/t
    log_z: float
    poles: np.ndarray  # E/U, or E/(r U)
    weights: np.ndarray  # f, or f/r in the low manifold
    modes: np.ndarray | None  # transition amplitudes for f_eff, b0, b1
    dimension: int
    largest_block: int
    nf: float
    fields: tuple

    def green(self, z):
        z = np.asarray(z, complex)
        out = np.empty(z.size, complex)
        step = max(1, 262144//self.poles.size)
        for i in range(0, z.size, step):
            out[i:i+step] = (1/(z.ravel()[i:i+step, None]-self.poles)) @ self.weights
        return out.reshape(z.shape)[()]

    @property
    def h(self):
        if self.t is not None:
            raise ValueError("Only the scaled theory predicts the leading satellite mass")
        return 4*(self.n-2)*self.x/(9*self.n)


def solve(n, xi, width, t=None, representation="gt", *, fields=(0., 0., 0.)):
    """Full thermal Lehmann sum or, for t=None, its independent exchange limit.

    At symmetry width is the bath half-splitting in units of v²/U. In the
    full calculation fields=(mu_f, e0, e1) in units of U allow asymmetric
    chains, with width*t² the hopping between bath levels. The limits on problem
    sizes keep the reference implementation within ordinary laptop memory.
    """
    if (not isinstance(n, (int, np.integer)) or n < 2 or n % 2 or n > 8 or
            (representation == "fock" and n > 4)):
        raise ValueError("Even 2 <= N <= 8 (Fock test up to 4) required")
    if not np.isfinite([xi, width]).all() or xi <= 0 or width < 0:
        raise ValueError("Positive xi and nonnegative finite half-splitting required")
    if t is not None and (not np.isfinite(t) or t <= 0):
        raise ValueError("Positive finite t required")
    if len(fields) != 3 or not np.isfinite(fields).all() or (t is None and any(fields)):
        raise ValueError("Nonzero fields only allowed for the full thermal trace")
    beta = xi if t is None else xi/(t*t)
    tags = [_fock((q,)) for q in range(4)]
    groups = []
    for multiplicity, other in spectators(n-1, representation):
        group = [_block(_extend(tag, other), n, width, t, fields) for tag in tags]
        groups.append((multiplicity, len(other.count), group))
    size = sum(g*sum(len(h.energy) for h in group) for g, _, group in groups)
    if size != (comb(n, n//2)*4**n if t is None else 8**n):
        raise ArithmeticError("Incorrect total Fock dimension")
    largest = max(len(h.energy) for _, _, group in groups for h in group)
    minimum = min(h.energy[0] for _, _, group in groups for h in group if len(h.energy))
    z = x = y = nf = 0.
    frequencies, amplitudes = [], []
    for mult, dim, group in groups:
        therm = [mult*np.exp(-beta*(h.energy-minimum)) for h in group]
        for p, h in zip(therm, group, strict=True):
            z += p.sum()
            x += p @ h.charge
            y += p @ h.mixing
            nf += p @ h.nf
        for k, (left, right) in enumerate(zip(group, group[1:])):
            if not len(left.energy) or not len(right.energy):
                continue
            f = _add(k, dim, 0)
            if t is None:
                # First-order correction to initial AND final states.
                f = -2*(right.a @ f+f @ left.a)
            operators = [f] if t is not None else [f, _add(k, dim, 1), _add(k, dim, 2)]
            p = therm[k][:, None]+therm[k+1]
            e = right.energy-left.energy[:, None]
            keep = p > 0
            if not keep.any():
                continue
            frequencies.append(e[keep])
            amplitudes.append(np.array([(left.vectors.T @ op.T @ right.vectors)[keep]
                                        for op in operators])*np.sqrt(p[keep]))
    modes = np.concatenate(amplitudes, axis=1)/sqrt(z)
    return Spectrum(n, width, xi, t, x/z, y/z, np.log(z)-beta*minimum,
                    np.concatenate(frequencies), modes[0]**2, modes if t is None else None,
                    size, largest, nf/z, tuple(fields))
