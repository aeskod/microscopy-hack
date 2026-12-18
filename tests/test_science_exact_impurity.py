"""Independent Fock-space and sum-rule tests of the finite-bath reference."""

from unittest import TestCase

import numpy as np
from scipy.special import expit

from cascade_science.exact_impurity import solve


def full_fock(n, beta, u, mu, bath, hybrid, z):
    """Full 4**N matrix with all f modes before all b modes, including signs."""
    size = 1 << (2 * n)
    modes = []
    for i in range(2 * n):
        c = np.zeros((size, size))
        bit = 1 << i
        for state in range(size):
            if state & bit:
                c[state ^ bit, state] = (-1) ** (state & (bit - 1)).bit_count()
        modes.append(c)
    numbers = [c.T @ c for c in modes]
    charge = sum(numbers[:n]) - 0.5 * n * np.eye(size)
    hop = sum(f.T @ b for f, b in zip(modes[:n], modes[n:]))
    h = 0.5 * u * (charge @ charge) - mu * charge + bath * sum(numbers[n:]) + hybrid * (hop + hop.T)
    energy, vectors = np.linalg.eigh(h)
    prob = np.exp(-beta * energy)
    log_partition = np.log(prob.sum())
    prob /= prob.sum()
    rho = (vectors * prob) @ vectors.T
    occupation = np.trace(rho @ numbers[0])
    pair = np.trace(rho @ numbers[0] @ numbers[1])
    strengths = (vectors.T @ modes[0] @ vectors)**2 * (prob[:, None] + prob)
    green = np.array([(strengths / (w + energy[:, None] - energy)).sum() for w in z])
    return occupation, pair, log_partition, green


class ExactImpurityTests(TestCase):
    z = np.array([0.25j, 2j, -3 + 0.4j, 8 + 1.2j])

    def test_sector_reduction_against_full_fock_space(self):
        for n in (2, 3):
            args = (n, 0.83, 6.7, -2.3, 1.2, -1.56)
            result = solve(*args)
            occ, pair, log_z, green = full_fock(*args, self.z)
            np.testing.assert_allclose([result.n, result.pair, result.log_partition],
                                       [occ, pair, log_z], atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(result.green(self.z), green, atol=1e-12, rtol=1e-12)

    def test_free_two_level_system(self):
        beta, mu, bath, hybrid = 0.7, 1.3, -0.6, 2.7
        result = solve(8, beta, 0, mu, bath, hybrid)
        energy, vectors = np.linalg.eigh([[-mu, hybrid], [hybrid, bath]])
        n = (vectors[0]**2) @ expit(-beta * energy)
        np.testing.assert_allclose([result.n, result.pair], [n, n**2], atol=1e-13, rtol=1e-13)
        g = 1 / (self.z + mu - hybrid**2 / (self.z - bath))
        np.testing.assert_allclose(result.green(self.z), g, atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(result.sigma(self.z), 0, atol=1e-12)

    def test_atomic_limit_by_enumeration(self):
        beta, u, mu, bath = 0.95, 58.16, 86.0, -1.8
        result = solve(8, beta, u, mu, bath, 0)
        m = np.array([state.bit_count() for state in range(256)])
        energy = 0.5 * u * (m - 4)**2 - mu * (m - 4)
        p = np.exp(-beta * (energy - energy.min()))
        p /= p.sum()
        self.assertAlmostEqual(result.n, p @ m / 8)
        self.assertAlmostEqual(result.pair, p @ (m * (m - 1)) / 56)
        transitions = energy[1::2] - energy[::2]
        expected = np.sum((p[::2] + p[1::2]) / (self.z[:, None] - transitions), axis=1)
        np.testing.assert_allclose(result.green(self.z), expected, atol=1e-13, rtol=1e-13)

    def test_sum_rules_and_particle_hole_conjugation(self):
        beta, u, mu, bath, v = 1.0, 58.16, 76.2, -1.4, 6.3
        a = solve(8, beta, u, mu, bath, v)
        b = solve(8, beta, u, -mu, -bath, v)
        n, pair = a.n, a.pair
        self.assertTrue((a.weights >= 0).all())
        self.assertAlmostEqual(a.weights.sum(), 1.0, places=12)
        self.assertAlmostEqual(a.weights @ expit(-beta * a.poles), n, places=12)
        center = 7 * u * (n - 0.5) - mu
        variance = v**2 + 7 * u**2 * (n + 6 * pair - 7 * n**2)
        self.assertAlmostEqual(a.weights @ a.poles, center, places=10)
        self.assertAlmostEqual(a.weights @ (a.poles - center)**2, variance, places=8)
        self.assertAlmostEqual(b.n, 1 - n, places=12)
        self.assertAlmostEqual(b.pair, 1 - 2 * n + pair, places=12)
        np.testing.assert_allclose(b.green(-self.z), -a.green(self.z), atol=1e-11, rtol=1e-11)
        self.assertLess(a.sigma(1j).imag, 0)

    def test_grand_potential_derivatives_at_fixed_bath(self):
        beta, u, mu, step = 0.4, 3.9, -1.3, 1e-5

        def model(u, mu):
            return solve(4, beta, u, mu, 0.7, 1.5)

        x = model(u, mu)
        dmu = (model(u, mu + step).log_partition - model(u, mu - step).log_partition) / (2 * step)
        du = (model(u + step, mu).log_partition - model(u - step, mu).log_partition) / (2 * step)
        self.assertAlmostEqual(dmu, beta * (4 * x.n - 2), places=8)
        self.assertAlmostEqual(du, -0.5 * beta * (12 * x.pair - 12 * x.n + 4), places=8)

    def test_invalid_input(self):
        for args in [(1, 1, 0, 0, 0, 0), (2, -1, 0, 0, 0, 0), (2, 1, np.nan, 0, 0, 0)]:
            with self.assertRaises(ValueError):
                solve(*args)
