"""Independent SU(N) impurity benchmark with one bath level per flavor.

K = U/2 (M_f - N/2)^2 - mu (M_f - N/2) + bath M_b
    + hybrid sum_i (f_i^dagger b_i + b_i^dagger f_i).

Energies are in meV, beta in 1/meV. The bath energy already includes its
chemical potential. This finite system has a discrete Lehmann spectrum.
"""

from dataclasses import dataclass
from math import comb
from operator import index

import numpy as np


@dataclass(frozen=True)
class Impurity:
    n_flavors: int
    u: float
    mu: float
    bath: float
    hybrid: float
    n: float
    pair: float
    log_partition: float
    poles: np.ndarray
    weights: np.ndarray
    charge_energy: float  # <(M - N/2)^2>/2, direct positive trace
    mixing: float  # <dK/d(hybrid)> summed over all equivalent flavors

    def green(self, z):
        """Per-flavor propagator at complex frequencies off the poles."""
        z = np.asarray(z, dtype=complex)
        out = np.empty(z.size, dtype=complex)
        # Bound the size of the frequency-by-transition temporary arrays.
        step = max(1, 262144 // self.poles.size)
        flat = z.ravel()
        for start in range(0, z.size, step):
            part = slice(start, start + step)
            out[part] = np.sum(self.weights / (flat[part, None] - self.poles), axis=1)
        return out.reshape(z.shape)[()]

    def sigma(self, z):
        """Dynamical self-energy with the centered Hartree shift removed."""
        z = np.asarray(z, dtype=complex)
        hartree = self.u * (self.n_flavors - 1) * (self.n - 0.5)
        return z + self.mu - hartree - self.hybrid**2 / (z - self.bath) - 1 / self.green(z)


@dataclass(frozen=True)
class _Block:
    energy: np.ndarray
    vectors: np.ndarray
    count_f: np.ndarray


def _sectors(n_flavors, u, mu, bath, hybrid):
    # Keep the measured flavor first in the Fock ordering. Each spectator
    # conserves q_i = n_fi + n_bi. Only the k singly occupied pairs can flip.
    spectators = n_flavors - 1
    for k in range(spectators + 1):
        for doubles in range(spectators - k + 1):
            choices = comb(spectators, k) * comb(spectators - k, doubles)
            # Decompose the k pseudospins into irreducible spins j = k/2 - l.
            for l in range(k // 2 + 1):
                copies = comb(k, l) - (comb(k, l - 1) if l else 0)
                m = np.arange(l, k - l + 1, dtype=float)
                mf = doubles + m
                mb = doubles + k - m
                flip = hybrid * np.sqrt((m[:-1] - l + 1) * (k - l - m[:-1]))
                off = np.diag(flip, 1) + np.diag(flip, -1)

                def h(f, b):
                    charge = mf + f - n_flavors / 2
                    diagonal = 0.5 * u * charge**2 - mu * charge + bath * (mb + b)
                    return np.diag(diagonal) + off

                # Measured flavor q=1 is ordered (bath occupied, f occupied).
                link = hybrid * np.eye(m.size)
                single = np.block([[h(0, 1), link], [link, h(1, 0)]])
                empty = _Block(*np.linalg.eigh(h(0, 0)), mf)
                one = _Block(*np.linalg.eigh(single), np.r_[mf, mf + 1])
                both = _Block(*np.linalg.eigh(h(1, 1)), mf + 1)
                yield choices * copies, (empty, one, both)


def solve(n_flavors, beta, u, mu, bath, hybrid):
    """Diagonalize all sectors and return the exact grand-canonical impurity.

    n = <n_fi>, pair = <n_fi n_fj> for distinct i and j. The largest matrix
    has dimension 2N. Pole weights include all spectator multiplicities.
    """
    n_flavors = index(n_flavors)
    beta, u, mu, bath, hybrid = map(float, (beta, u, mu, bath, hybrid))
    if n_flavors < 2 or beta < 0 or not np.isfinite([beta, u, mu, bath, hybrid]).all():
        raise ValueError("Require N >= 2, beta >= 0 and finite model parameters")

    sectors = list(_sectors(n_flavors, u, mu, bath, hybrid))
    ground = min(block.energy[0] for _, blocks in sectors for block in blocks)
    partition = number = pairs = charge = mixing = 0.0
    poles, weights = [], []
    for multiplicity, blocks in sectors:
        thermal = [multiplicity * np.exp(-beta * (b.energy - ground)) for b in blocks]
        for block, p in zip(blocks, thermal):
            diagonal = (block.vectors**2) @ p
            partition += p.sum()
            number += diagonal @ block.count_f
            pairs += diagonal @ (block.count_f * (block.count_f - 1))
            charge += .5 * (diagonal @ (block.count_f - n_flavors/2)**2)

        # f† sends |empty> to |f> and |bath> to |both>. Spectators are unchanged.
        empty, one, both = blocks
        bath_rows, f_rows = np.split(one.vectors, 2)
        # Only q=1 of the measured flavor has a hopping matrix element.
        mixing += 2*n_flavors * (thermal[1] @ np.sum(bath_rows*f_rows, axis=0))
        amplitudes = (f_rows.T @ empty.vectors, both.vectors.T @ bath_rows)
        for i, amplitude in enumerate(amplitudes):
            delta = blocks[i + 1].energy[:, None] - blocks[i].energy
            weight = (thermal[i + 1][:, None] + thermal[i]) * amplitude**2
            keep = weight > 0
            poles.append(delta[keep])
            weights.append(weight[keep])

    n = number / (n_flavors * partition)
    pair = pairs / (n_flavors * (n_flavors - 1) * partition)
    log_partition = np.log(partition) - beta * ground
    return Impurity(n_flavors, u, mu, bath, hybrid, float(n), float(pair), float(log_partition),
                    np.concatenate(poles), np.concatenate(weights) / partition,
                    float(charge/partition), float(mixing/partition))
