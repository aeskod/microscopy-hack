"""Continuous-time hybridization expansion for diagonal SU(N) density impurities.

Independent Monte Carlo check of an impurity at a *fixed* bath. Imaginary
times in the sampler are fractions of beta. The input tabulates -Delta(tau)
for 0+ <= tau <= beta-, in meV^2. No continuation to the real axis.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from numba import njit
import numpy as np
from scipy.special import log_expit


def discrete_bath(beta, energies, couplings, intervals=4096):
    e = np.asarray(energies, dtype=float)
    v = np.asarray(couplings, dtype=float)
    if e.ndim != 1 or e.shape != v.shape or beta <= 0:
        raise ValueError("Invalid bath parameters")
    t = np.linspace(0, beta, intervals + 1)
    return np.exp(log_expit(beta * e) - t[:, None] * e) @ v**2


@njit(cache=True)
def _length(events, count, full, a, b):
    """Occupation time on [a,b) for a cyclic configuration, 0 <= a <= b <= 1."""
    result = 0.
    for j in range(count):
        t = events[j]
        if t >= b:
            break
        if full and t > a:
            result += t - a
        a = max(t, a)
        full = 1 - full
    if full:
        result += b - a
    return result


@njit(cache=True)
def _bath_matrix(events, order, full, bath, matrix):
    m = len(bath) - 1
    for i in range(order):
        for j in range(order):
            t = events[2*i+full] - events[2*j+1-full]
            x = (t % 1.) * m
            k = min(int(x), m-1)
            value = bath[k] + (x-k) * (bath[k+1]-bath[k])
            matrix[i, j] = value if t < 0 else -value


@njit(cache=True)
def _log_weight(events, order, full, bath, matrix):
    _bath_matrix(events, order, full, bath, matrix)
    # Sorted creation and destruction times. A wrapping occupation needs
    # the trace sign and a cyclic permutation of one set of endpoints.
    negative = (full * order) % 2
    total = 0.
    for i in range(order):
        pivot = i
        for j in range(i+1, order):
            if abs(matrix[j, i]) > abs(matrix[pivot, i]):
                pivot = j
        if pivot != i:
            for j in range(i, order):
                matrix[pivot, j], matrix[i, j] = matrix[i, j], matrix[pivot, j]
            negative = 1-negative
        a = matrix[i, i]
        if a == 0:
            return -np.inf
        if a < 0:
            negative = 1-negative
        total += np.log(abs(a))
        for j in range(i+1, order):
            v = matrix[j, i] / a
            for l in range(i+1, order):
                matrix[j, l] -= v * matrix[i, l]
    if negative:
        raise FloatingPointError("Hybridization determinant sign inconsistent with a diagonal bath")
    return total


@njit(cache=True)
def _propose(t, count, full, move, beta, trial):
    """Return endpoint count, initial occupation, signed flipped arc and log q_reverse/q."""
    if move == 0:  # insert segment OR antisegment, according to occupation at a
        a = np.random.random()
        i = 0
        while i < count and t[i] < a:
            i += 1
        limit = 1. if count == 0 else (t[i % count]-a) % 1.
        length = limit * np.random.random()
        if length == 0:
            return -1, 0, 0., 0., 0, 0.
        b = a + length
        change = 1 - 2 * ((full+i) % 2)
        if b >= 1:
            trial[0] = b - 1
            for j in range(count):
                trial[j+1] = t[j]
            trial[count+1] = a
        else:
            for j in range(count):
                trial[j if j < i else j+2] = t[j]
            trial[i], trial[i+1] = a, b
        return count+2, full ^ int(b >= 1), a, length, change, np.log(beta**2*limit/(count+2))
    if move == 3:  # empty <-> occupied line
        if count:
            return -1, 0, 0., 0., 0, 0.
        return 0, 1-full, 0., 1., 1-2*full, 0.
    if count == 0:
        return -1, 0, 0., 0., 0, 0.
    i = np.random.randint(count)
    a = t[i]
    after = (full+i+1) % 2
    if move == 1:  # remove either occupied or empty arc with probability 1/(2k)
        following = (i+1) % count
        length = (t[following]-a) % 1.
        limit = 1. if count == 2 else (t[(i+2) % count]-a) % 1.
        dest = 0
        for j in range(count):
            if j != i and j != following:
                trial[dest] = t[j]
                dest += 1
        return count-2, full ^ int(following == 0), a, length, 1-2*after, np.log(count/(beta**2*limit))
    # Move a boundary uniformly between its two neighbours. Reverse has same density.
    lo = t[i-1] if i else t[-1+count]-1
    hi = t[i+1] if i+1 < count else t[0]+1
    b = lo + (hi-lo)*np.random.random()
    wrap = b < 0 or b >= 1
    for j in range(count):
        if j != i:
            trial[j + int(b >= 1) - int(b < 0)] = t[j]
    trial[0 if b >= 1 else count-1 if b < 0 else i] = b % 1.
    change = (1-2*after) if b > a else (2*after-1)
    return count, full ^ int(wrap), min(a, b) % 1., abs(b-a), change, 0.


@njit(cache=True)
def _measure(events, counts, initial, bath, beta, out):
    """Remove one hybridization line to measure G(iw), averaged over flavors."""
    flavors = len(counts)
    for color in range(flavors):
        t = events[color]
        k = counts[color] // 2
        if not k:
            continue
        full = initial[color]
        mat = np.empty((k, k))
        _bath_matrix(t, k, full, bath, mat)
        inv = np.linalg.inv(mat)
        for i in range(k):
            for j in range(k):
                dx = t[2*j+1-full] - t[2*i+full]
                z = np.exp(1j*np.pi*dx)
                phase = -inv[j, i] * z / (beta*flavors)
                z *= z
                for n in range(len(out)):
                    out[n] += phase
                    phase *= z


@njit(cache=True)
def _shells(events, counts, initial, values):
    """Integrate charge probabilities and count charge-decorated hopping vertices."""
    pos = np.zeros_like(counts)
    q, last, weight = initial.sum(), 0., 0.
    for _ in range(counts.sum()):
        when, color = 2., -1
        for j in range(len(counts)):
            if pos[j] < counts[j] and events[j, pos[j]] < when:
                when, color = events[j, pos[j]], j
        if color < 0 or when < last or when > 1.:
            raise ValueError("Invalid event ordering")
        values[q] += when-last
        before = (initial[color]+pos[color]) % 2
        weight += q-before-.5*(len(counts)-1)
        q += 1-2*before
        pos[color] += 1
        last = when
    if q != initial.sum():
        raise ValueError("Charge path failed to close")
    values[q] += 1.-last
    return weight


@njit(cache=True, nogil=True)
def _chain(seed, nf, u, mu, beta, bath, initial_charge, warm, blocks, draws, skip, frequencies, cap,
           measure_charge):
    np.random.seed(seed)
    initial = (np.arange(nf) < initial_charge).astype(np.int64)
    counts = np.zeros(nf, np.int64)
    logs = np.zeros(nf)
    events, trial = np.zeros((nf, 2*cap)), np.zeros(2*cap)
    work = np.empty((cap, cap))
    n = float(initial_charge)
    pairs = n * (n-1)/2
    values = np.zeros((blocks, 4+(nf+2 if measure_charge else 0)))
    propagator = np.zeros((blocks, frequencies), np.complex128)
    accepted = np.zeros(4, np.int64)
    attempted = np.zeros(4, np.int64)
    largest = 0
    for draw in range(-warm, blocks*draws):
        for _ in range(skip):
            color = np.random.randint(nf)
            r = np.random.random()
            move = 0 if r < .34 else 1 if r < .68 else 2 if r < .96 else 3
            attempted[move] += 1
            if move == 0 and counts[color] == 2*cap:
                raise OverflowError("Increase expansion-order buffer")
            count, full, a, length, change, rev = _propose(
                events[color], counts[color], initial[color], move, beta, trial)
            if count < 0:
                continue
            new = _log_weight(trial, count//2, full, bath, work)
            overlap = 0.
            b = a+length
            for h in range(nf):
                if h == color:
                    continue
                overlap += _length(events[h], counts[h], initial[h], a, min(1., b))
                if b > 1.:
                    overlap += _length(events[h], counts[h], initial[h], 0., b-1.)
            action = beta*change*((-.5*(nf-1)*u-mu)*length + u*overlap)
            if np.log(np.random.random()) < new - logs[color] + rev - action:
                accepted[move] += 1
                logs[color], initial[color], counts[color] = new, full, count
                for j in range(count):
                    events[color, j] = trial[j]
                n += change * length
                pairs += change * overlap
                largest = max(largest, count//2)
        if draw >= 0:
            bidx = draw // draws
            values[bidx, 0] += n / nf
            values[bidx, 1] += 2*pairs/(nf*(nf-1))
            values[bidx, 2] += .5 * counts.sum()
            values[bidx, 3] += n*n
            if measure_charge:
                vertices = _shells(events, counts, initial, values[bidx, 4:5+nf])
                values[bidx, 5+nf] -= vertices/(beta*nf)
            if frequencies:
                _measure(events, counts, initial, bath, beta, propagator[bidx])
    # Independently recount lengths and overlaps at the terminal configuration.
    ncheck, pcheck = 0., 0.
    for h in range(nf):
        ncheck += _length(events[h], counts[h], initial[h], 0., 1.)
        for j in range(-initial[h], counts[h], 2):
            a = 0. if j < 0 else events[h, j]
            b = 1. if j+1 == counts[h] else events[h, j+1]
            for other in range(h):
                pcheck += _length(events[other], counts[other], initial[other], a, b)
    if abs(ncheck-n) > 1e-7 or abs(pcheck-pairs) > 1e-7:
        raise ArithmeticError("Inconsistent segment lengths or overlaps")
    return values/draws, propagator/draws, accepted, attempted, largest


@dataclass(frozen=True)
class Estimate:
    samples: np.ndarray
    green: np.ndarray
    acceptance: np.ndarray
    max_order: int
    charge2: np.ndarray
    shells: np.ndarray | None = None
    weighted_hopping: np.ndarray | None = None


def simulate(beta, u, mu, bath, *, flavors=8, seed=1481, chains=4, warm=5000,
             blocks=20, draws=1000, skip=64, frequencies=2, cap=48, workers=4, measure_charge=False):
    """Independent chains with overdispersed starting occupations.

    warm and draws count retained-time units, each separated by skip proposals.
    samples[chain, block, :] stores n, D and expansion order. green has
    the same first two axes. Leave chains intact when estimating uncertainty.
    Set measure_charge to add the shell histogram and charge-weighted hopping.
    """
    bath = np.asarray(bath, dtype=float)
    if (not np.isfinite([beta, u, mu]).all() or beta <= 0 or flavors < 2 or
            bath.ndim != 1 or bath.size < 2 or not np.isfinite(bath).all() or np.min(bath) < 0
            or min(chains, blocks, draws, skip, cap, workers) < 1 or min(warm, frequencies) < 0):
        raise ValueError("Invalid CT-HYB inputs")
    if not bath.any() and frequencies:
        raise ValueError("The line-removal estimator requires nonzero hybridization")
    starts = np.rint(np.linspace(0, flavors, chains)).astype(int)
    seeds = np.random.SeedSequence(seed).generate_state(chains)

    def run(i):
        return _chain(int(seeds[i]), flavors, u, mu, beta, bath, int(starts[i]),
                      warm, blocks, draws, skip, frequencies, cap, measure_charge)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        values, green, accepted, attempted, largest = zip(*pool.map(run, range(chains)))
    values = np.array(values)
    return Estimate(values[:, :, :3], np.array(green),
                    np.sum(accepted, axis=0) / np.maximum(1, np.sum(attempted, axis=0)),
                    max(largest), values[:, :, 3],
                    values[:, :, 4:5+flavors] if measure_charge else None,
                    values[:, :, 5+flavors] if measure_charge else None)
