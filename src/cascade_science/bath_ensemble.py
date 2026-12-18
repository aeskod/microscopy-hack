"""Causal quadrature over sampled Anderson baths at positive temperature.

Bath coordinates and complex frequencies expressed in units of U>0.
All samples include the interacting Hartree term. The auxiliary Green
functions are re-embedded in the specified, unchanged target bath.
"""
from dataclasses import dataclass
from math import comb

import numpy as np

from .atomic_chain import Chain
from .exact_impurity import solve
from .tail_probe import Shell, auxiliary, spectra, stieltjes


@dataclass(frozen=True)
class Bath:
    flavors: int
    beta: float
    mu: float
    levels: tuple
    weights: tuple

    def __post_init__(self):
        if (type(self.flavors) is not int or not 2 <= self.flavors <= 8 or self.beta <= 0
                or not self.levels or len(self.levels) != len(self.weights)
                or min(self.weights) < 0 or sum(self.weights) <= 0
                or not np.isfinite([self.beta, self.mu, *self.levels, *self.weights, sum(self.weights)]).all()):
            raise ValueError("Require positive temperature, finite fields and a nonzero positive bath")

    def delta(self, z):
        return sum(w/(z-x) for x, w in zip(self.levels, self.weights, strict=True))

    def group(self, levels, weights):
        return Bath(self.flavors, self.beta, self.mu, tuple(levels), tuple(weights))

    def two(self, prob):
        if not 0 <= prob <= 1 or len(self.levels) != 2:
            raise ValueError("Select a probability for two levels")
        w = sum(self.weights)
        return self.group(self.levels, (prob*w, (1-prob)*w))

    def shell(self):
        if len(self.levels) != 2 or max(map(abs, self.levels)) > 2:
            raise ValueError("The two-level benchmark uses |e|<=2U")
        return Shell(self.flavors, self.beta, self.mu, 32., self.levels, self.weights)


@dataclass(frozen=True)
class Sample:
    n: float
    pair: float
    sigma: np.ndarray
    g: np.ndarray


def exact(problem, z):
    """An exact sample with one or two energies, zero-weight levels omitted."""
    z = nodes(z)
    p = problem.flavors-1
    live = [(e, w) for e, w in zip(problem.levels, problem.weights, strict=True) if w > 0]
    if len(live) == 1:
        e, w = live[0]
        a = solve(problem.flavors, problem.beta, 1., problem.mu, e, np.sqrt(w))
        g, n, pair = a.green(z), a.n, a.pair
        s = z+problem.mu-w/(z-e)-1/g
    elif len(live) == 2:
        levels, weights = zip(*live, strict=True)
        q = problem.group(levels, weights).shell()
        n, pair, _, e, v, b = spectra(q)
        g, composite = stieltjes(z, e, v, b)
        bare = z+problem.mu-p*(n-.5)-problem.delta(z)
        s = p*(n-.5)+composite-composite**2/(bare+composite)
        if max(abs(g-1/(z+problem.mu-problem.delta(z)-s))) > 2.e-9:
            raise ArithmeticError("Violation of the bath sample identity")
    else:
        raise ValueError("Exact solver supports up to two distinct active bath energies")
    if not np.isfinite(s).all() or max(s.imag) > 1.e-9 or max(g.imag) >= 0:
        raise ArithmeticError("Nonfinite or noncausal sample")
    return Sample(n, pair, s, g)


def nodes(z):
    z = np.asarray(z, complex)
    if z.ndim != 1 or not z.size or not np.isfinite(z).all() or min(z.imag) <= 0:
        raise ValueError("Require a finite list of frequencies in the open upper half-plane")
    return z


def oracle_ipt(problem, z, n, pair):
    """IPT at exact densities, no additional eta or manual cutoff."""
    z = nodes(z)
    p = problem.flavors-1
    q = problem.shell()
    m, e, w = auxiliary(q, n)
    value, = stieltjes(z, e, w)
    atom = Chain.build(q.beta, 1., q.mu, q.n)
    c = p*(n*(1-n)+(p-1)*(pair-n*n))
    return p*(n-.5)+c*value/(1+atom.correction(z, m, 0.)*value)


@dataclass(frozen=True)
class Estimate:
    n: float
    pair: float
    embedded: np.ndarray
    sigma: np.ndarray
    mean_sigma: np.ndarray
    mean_g: np.ndarray
    variance: float
    loss: float
    sd_g: np.ndarray
    sd_sigma: np.ndarray


def combine(problem, z, prob, samples):
    """Average on a common target bath and infer the effective self-energy."""
    z = nodes(z)
    a = np.asarray(prob, float)
    if (a.shape != (len(samples),) or np.any(a < 0) or not np.isfinite(a).all()
            or abs(a.sum()-1.) > 1.e-11):
        raise ValueError("Require a discrete probability measure")
    a = a/a.sum()
    n, pair = np.array([(q.n, q.pair) for q in samples]).T
    s = np.stack([q.sigma for q in samples])
    g = np.stack([q.g for q in samples])
    if (s.shape != (len(a), len(z)) or g.shape != s.shape or not np.isfinite([n, pair]).all()
            or not np.isfinite([s, g]).all() or max(s.imag.ravel()) > 1.e-9 or max(g.imag.ravel()) >= 0):
        raise ValueError("Invalid sample data")
    d = z+problem.mu-problem.delta(z)
    common = 1/(d-s)
    embedded = a@common
    mean_sigma = a@s
    value = d-1/embedded
    if max(value.imag) > 1.e-9 or not np.isfinite(value).all():
        raise ArithmeticError("Lost causality under re-embedding")
    variance = a@(n-a@n)**2
    return Estimate(a@n, a@pair, embedded, value, mean_sigma, a@g, variance,
                    (problem.flavors-1)**2*variance, np.sqrt(a@abs(common-embedded)**2),
                    np.sqrt(a@abs(s-mean_sigma)**2))


def one_level_quadrature(problem, z):
    """Deterministic k=1 rule for an arbitrary positive discrete target hybridization."""
    mass = sum(problem.weights)
    samples = [exact(problem.group([e], [mass]), z) for e in problem.levels]
    return combine(problem, z, np.array(problem.weights)/mass, samples)


def binomial(problem, z, k, cache=None):
    """Exact average over k IID levels from a two-point distribution. No sampling noise."""
    if type(k) is not int or not 1 <= k <= 1024 or len(problem.levels) != 2:
        raise ValueError("Require a two-level target and 1..1024 independent draws")
    z = nodes(z)
    if cache is None:
        cache = {}
    p = problem.weights[0]/sum(problem.weights)
    # Integer binomial coefficients, probabilities computed at extended precision.
    prob, samples = [], []
    for j in range(k+1):
        weight = np.longdouble(comb(k, j))*np.longdouble(p)**j*np.longdouble(1-p)**(k-j)
        if float(weight) == 0:
            continue
        s = problem.two(j/k)
        key = (s, z.tobytes())
        if key not in cache:
            cache[key] = exact(s, z)
        samples.append(cache[key])
        prob.append(float(weight))
    return combine(problem, z, prob, samples)


def measures(problem, z, truth, result, ipt):
    """Compare full self-energies and four different Green functions, on the same target."""
    d = z+problem.mu-problem.delta(z)
    pairs = {"sigma": result.sigma, "mean_sigma": result.mean_sigma, "ipt": ipt}
    paired = {"embedded": result.embedded, "via_mean": 1/(d-result.mean_sigma),
              "plain": result.mean_g, "via_ipt": 1/(d-ipt)}
    data = dict(n=truth.n, pair=truth.pair, dn=result.n-truth.n, dd=result.pair-truth.pair,
                variance=result.variance, loss=result.loss, true_sigma0=abs(truth.sigma[0]),
                true_g0=abs(truth.g[0]), sd_g=result.sd_g[0], sd_sigma=result.sd_sigma[0],
                max_imag=max(result.sigma.imag), plain_imag=max((d-1/result.mean_g).imag))
    for group, target in [(pairs, truth.sigma), (paired, truth.g)]:
        for key, value in group.items():
            data[key+"_error"] = max(abs(value-target))
            data[key+"_first"] = abs(value[0]-target[0])
    return data
