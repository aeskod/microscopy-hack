import unittest

import numpy as np

from cascade_matcher.physical import _best_paths
from scripts.science_ipt_global_row import NODES, row_paths


class TestGlobalRow(unittest.TestCase):
    def test_each_profile_matches_explicit_replacement_of_both_signs(self):
        rng = np.random.default_rng(1419)
        # Distinct row sets with signed rows sharing one absolute filling index.
        nodes = np.array([[2, 1, 0, 1, 2], [3, 2, 0, 2, 3]])
        matrices = [rng.random((2, 4, 5, 3), dtype=np.float32) for _ in range(2)]
        powers = [rng.random((2, 5, 3), dtype=np.float32) for _ in range(2)]
        nu = rng.integers(5, size=(2, 5, 4))
        shifts = rng.integers(3, size=(6, 5, 4))
        scores, fits = row_paths(*matrices, *powers, 2.5, nodes, nu, shifts)
        for base in range(2):
            for node in (None, *range(NODES)):
                with self.subTest(base=base, node=node):
                    dot = matrices[base].copy()
                    power = powers[base].copy()
                    if node is not None:
                        for i, signed in enumerate(nodes):
                            chosen = signed == node
                            dot[i][:, chosen] = matrices[1 - base][i][:, chosen]
                            power[i, chosen] = powers[1 - base][i, chosen]
                    expected, gates, energies = _best_paths(dot, power, 2.5, np.arange(2), nu, shifts)
                    scenario = base if node is None else 2 + base * NODES + node
                    np.testing.assert_allclose(scores[:, scenario], expected, atol=1e-14, rtol=0.)
                    np.testing.assert_array_equal(fits[:, scenario], energies * shifts.shape[1] + gates)


if __name__ == "__main__":
    unittest.main()
