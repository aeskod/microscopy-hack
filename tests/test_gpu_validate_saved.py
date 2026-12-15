"""Accuracy checks for published map rows and independent saved-map comparisons."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import gpu_validate_saved as saved


class SavedGPUValidationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.w = np.array([-1., 0., 1.])
        self.params = dict(thf=dict(U=58.16))

    def publication(self, filling):
        path = self.root / "published.npz"
        bands = np.full((len(filling), len(self.w)), 1., dtype="f")
        np.savez(path, nu=filling, w=self.w, A_f=bands, A_c=bands*2, sigma=bands.astype("F"),
                 mu=np.full(len(filling), 1.), n_f=np.full(len(filling), .5), T_K=11.6, solver="lmf",
                 params_json=json.dumps(self.params))
        return path

    def checkpoint(self, path, nu, scale, *, w=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        spectrum = np.tile([-complex(0., scale*np.pi/4)], (len(self.w), 12))
        settings = dict(T=11.6, nu=nu, eta=.25, eta_s=0., sample_len=6, gamma_c=1., U=58.16, U2=2.22,
                        theta=1.06, W1=44.97, W3=50.94, V=49.25, J=16.61)
        hist = np.zeros((6, 10))
        hist[-1, [7, 8]] = (.004, .0004)
        np.savez(path, w=self.w if w is None else w, Gloc=spectrum, sig=np.ones(len(self.w), complex),
                 hist=hist, mu=2., nf=.6, amix=(.05, .2), terms=["lmf"], converged=True,
                 params_json=json.dumps(self.params), **settings)

    def test_uses_nominal_filenames_preserves_published_achieved_filling(self):
        path = self.publication(np.array([-.00005, .10005]))
        ref = saved.reference_map(path, "published")
        self.assertEqual(list(ref), [0., .1])
        self.assertEqual(f"{next(iter(ref)):+.2f}", "+0.00")
        self.assertEqual(ref[0.].nu, -.00005)
        self.assertEqual(ref[.1].nu, .10005)
        self.assertEqual(ref[.1].A_f.dtype, np.dtype("d"))
        with self.assertRaisesRegex(ValueError, "Expected unique nominal"):
            saved.reference_map(self.publication(np.array([-.004, .1])), "published")

    def test_reports_native_grid_point_difference_and_fill_tolerance(self):
        ref = saved.reference_map(self.publication(np.array([.09997])), "published")[.1]
        point = self.root / "nu_+0.10.npz"
        self.checkpoint(point, .10015, 1.5)
        got = saved.saved_point(point, "local")
        row = saved.point_row(.1, "published", "local", ref, got, "vs_published")
        self.assertAlmostEqual(row["A_f_rel_l2"], .5)
        self.assertAlmostEqual(row["A_c_rel_l2"], .5)
        self.assertAlmostEqual(row["sigma_rel_l2"], 0.)
        self.assertAlmostEqual(row["delta_nu"], .10015 - .09997)
        self.assertEqual(row["iterations"], 6)
        self.assertEqual(row["final_dSig"], .004)
        self.assertTrue(row["converged"])
        self.assertFalse(row["within_target_tol"])
        self.assertEqual(saved.aggregate([row])["converged_and_within_target_tol"], 0)
        self.assertAlmostEqual(row["delta_mu_meV"], 1.)
        self.assertAlmostEqual(row["delta_n_f"], .1)
        self.checkpoint(point, .1, 1., w=self.w + .01)
        with self.assertRaisesRegex(ValueError, "Frequency grids differ"):
            saved.point_row(.1, "published", "local", ref, saved.saved_point(point, "local"), "vs_published")

    def test_map_l2_weights_high_intensity_rows(self):
        ref = saved.reference_map(self.publication(np.array([.1, .2])), "published")
        p = self.root / "checkpoint.npz"
        rows = []
        for target, signal, candidate in ((.1, 1., 2.), (.2, 100., 99.)):
            ref[target].A_f *= signal
            ref[target].A_c *= signal
            self.checkpoint(p, target, candidate)
            rows.append(saved.point_row(target, "published", "local", ref[target],
                                        saved.saved_point(p, "local"), "vs_published"))
        result = saved.aggregate(rows)
        self.assertAlmostEqual(result["A_f_rel_l2"], np.sqrt(2./10001.))
        self.assertAlmostEqual(result["A_f_worst_point"]["rel_l2"], 1.)
        self.assertEqual(result["A_f_worst_point"]["nu_target"], .1)
        self.assertIsNone(saved.relative_l2(1., 0.))
        self.assertEqual(saved.relative_l2(0., 0.), 0.)

    def test_direct_report_labels_missing_raw_and_recomputes_when_available(self):
        base = self.root / "outputs/next/direct"
        base.mkdir(parents=True)
        p = base / "report.json"
        old = dict(baseline="resident", candidate="accelerated", device="test", all_converged=True,
                   spectra_valid=False, settings=dict(T=11.6),
                   relative_l2=[dict(resident="old", accelerated="new", overall={"A_f": 1., "A_c": 1.},
                                     points=[{"nu": 1.8, "A_f": 1., "A_c": 1.}])])
        p.write_text(json.dumps(old))
        result = saved.direct_report_check(self.root)
        self.assertEqual(result["raw_comparisons_performed"], 0)
        self.assertFalse(result["spectra_valid"])
        self.assertEqual(result["comparisons"][0]["recorded_focus_rel_l2"][0]["nu"], 1.8)
        self.checkpoint(base / "old/nu_+1.80.npz", 1.8, 1.)
        self.checkpoint(base / "new/nu_+1.80.npz", 1.8, 2.)
        result = saved.direct_report_check(self.root)
        self.assertEqual(result["raw_comparisons_performed"], 1)
        self.assertTrue(result["comparisons"][0]["matches_report"])
        self.checkpoint(base / "new/nu_+1.80.npz", 1.8, 3.)
        self.assertFalse(saved.direct_report_check(self.root)["comparisons"][0]["matches_report"])


if __name__ == "__main__":
    unittest.main()
