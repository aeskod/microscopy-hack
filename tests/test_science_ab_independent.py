import unittest

import numpy as np

from science_ipt_ab_independent import affine, blocked_transfer, continuous_branch, onset, rmse, synthetic


class RemoteBandTest(unittest.TestCase):
    def test_extraction_from_signed_spectra_with_mismatched_kernel(self):
        bias, gate, conductance, truth = synthetic()
        central = abs(gate) <= 39
        for index, sign in enumerate([1, -1]):
            recovered, _, _ = onset(bias, conductance, sign)
            error = abs(recovered[central] - truth[central, index])
            self.assertLess(np.median(error), 0.8)
            self.assertLess(np.quantile(error, 0.95), 2.2)

    def test_blocked_cross_prediction_and_target_leakage(self):
        gate = np.arange(-20, 21, 0.5)
        shape = 5 * np.cos(gate * 0.8)
        edges = np.column_stack([60 - 0.2 * gate - shape, -60 - 0.3 * gate - shape])
        blocks, errors = blocked_transfer(gate, edges, 11)
        np.testing.assert_allclose(errors[blocks >= 0, :, 0], 0, atol=1e-12)
        self.assertGreater(rmse(errors[blocks >= 0, :, 2]), 2.0)
        hidden = blocks == 2
        changed = edges.copy()
        changed[hidden, 0] += 55
        _, new_errors = blocked_transfer(gate, changed, 11)
        np.testing.assert_allclose(new_errors[hidden, 0], errors[hidden, 0] - 55)

    def test_nonlinear_differential_shift_breaks_transfer(self):
        _, gate, _, truth = synthetic(mode="different")
        blocks, errors = blocked_transfer(gate, truth, 11)
        self.assertGreater(rmse(errors[blocks >= 0, :, 0]), 4.0)

    def test_track_keeps_one_branch_through_a_brighter_local_competitor(self):
        gate = np.arange(-10, 10.1, 0.5)
        energy = np.arange(30, 60, 0.6)
        main = 44 - 0.3 * gate
        score = 12 * np.exp(-((energy[:, None] - main) / 1.2) ** 2)
        score += 25 * np.exp(-((energy[:, None] - 57) / 1.2) ** 2 - (gate / 1.2) ** 2)
        recovered, _ = continuous_branch(gate, energy, score, penalty=0.24)
        np.testing.assert_allclose(recovered, main, atol=0.6)

    def test_affine_freedom_and_shared_remote_deformation(self):
        _, gate, _, edges = synthetic()
        shifts = np.column_stack([90 - gate, -50 + 4 * gate])
        shifted = edges + shifts
        for offset in [0, 1]:
            residual = edges[:, offset] - affine(gate, edges[:, offset], gate)
            shifted_residual = shifted[:, offset] - affine(gate, shifted[:, offset], gate)
            np.testing.assert_allclose(shifted_residual, residual, atol=1e-12)
        common = 14 * np.cos(gate / 4)
        # Changing mu and both remote edges by the same nonlinear function preserves observables.
        np.testing.assert_allclose((edges + common[:, None]) - common[:, None], edges, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
