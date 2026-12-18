"""Controls for the full saved-state comparison. No simulator or GPU is required."""
import unittest

import numpy as np

from scripts import science_ipt_resolution_atlas as atlas


class Resolution(unittest.TestCase):
    def test_strict_boundary_and_false_flags(self):
        row = dict(nu="0.0", declared="True", valid="True", verified="True",
                   ds="0.0049", dd="0.0004", charge_error="0")
        self.assertEqual(atlas.classify(row, 0.)["status"], "verified")
        for key, cutoff in atlas.TOL.items():
            test = dict(row, **{key: cutoff})
            with self.assertRaisesRegex(ValueError, "Inconsistent flags"):
                atlas.classify(test, 0.)
            result = atlas.classify(dict(test, verified="False"), 0.)
            self.assertEqual((result["status"], result["ratio"]), ("residual", 1.))
        out = atlas.classify(dict(row, valid="False", verified="False"), 1.e-4)
        self.assertEqual(out["status"], "wrong_charge")

    def test_missing_and_rejected_do_not_become_pairs(self):
        def entry(x, y):
            return dict(status_l=x, status_r=y, paired=False)
        stats = atlas.summarize_pairs([entry("missing", "verified"), entry("verified", "residual"),
                                       entry("replay_error", "unconverged")])
        self.assertEqual([stats[k] for k in ("paired", "left_only", "right_only", "neither")],
                         [0, 1, 1, 1])
        self.assertNotIn("common_median", stats)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            atlas.unique([dict(nu=".1"), dict(nu="0.10")])
        with self.assertRaisesRegex(ValueError, "invalid"):
            atlas.unique([dict(nu=".101")])

    def test_missed_peak_and_direction_of_norm(self):
        def make(w, a):
            return atlas.State(np.array(w), np.array(a), np.ones(len(w)), np.ones(len(w), complex),
                               np.eye(12, dtype=complex))
        info = dict(mu=0., nf=.5, pair=.25, midpoint=0., sigma0_re=0., sigma0_im=0., negative=False)
        coarse = make([-1, 0, 1], [1, 1, 1])
        fine = make([-1, -.5, 0, .5, 1], [1, 1, 1, 2, 1])
        result = atlas.compare(coarse, fine, info, info)
        self.assertEqual(result["common"], 0.)
        self.assertAlmostEqual(result["native"], 1/np.sqrt(8))
        with self.assertRaisesRegex(ValueError, "Non-nested"):
            atlas.compare(fine, coarse, info, info)
        with self.assertRaisesRegex(ValueError, "Undefined"):
            atlas.relative(np.ones(2), np.zeros(2))

    def test_phase_partition_and_endpoint(self):
        w = np.arange(-2., 3.)
        f = np.array([0., 0., 4., 0., 12.])
        c = np.zeros(5)
        row = atlas.phases(w, f, c, 2)
        self.assertAlmostEqual(row["mass"], 1.)
        self.assertAlmostEqual(row["charge"], 4.)
        self.assertAlmostEqual(row["aligned"], 4.+12.*(1-np.tanh(atlas.BETA)))
        with self.assertRaisesRegex(ValueError, "partition"):
            atlas.phases(w, f, c, 3)

    def test_joint_does_not_impute_missing_states_or_mix_eta_with_h(self):
        base = dict(model="test", nu=1., released=True)
        states = [dict(**base, level=k, verified=True, margin=-.001) for k in atlas.STEPS]
        pairs = [dict(**base, left=a, right=b, paired=True, close=True, common=.001,
                      native=.09 if (a, b) == ("eighth", "reduced") else .001) for a, b in atlas.PAIRS]
        row, = atlas.intersections(states, pairs)
        self.assertTrue(row["all_negative"])
        self.assertEqual((row["fixed_eta"], row["late_h"], row["eta"]), (.001, .001, .09))
        states[-1].update(verified=False, margin=0.)
        for pair in pairs:
            if pair["right"] == "narrow":
                pair["paired"] = False
        row, = atlas.intersections(states, pairs)
        self.assertFalse(row["both_fine"])
        self.assertNotIn("all_negative", row)
        self.assertNotIn("fixed_eta", row)

    def test_wrapper_versions_do_not_exempt_solver_changes(self):
        common = ("scripts/science_ipt_replay.py", "scripts/science_ipt_weights.py",
                  "src/cascade_science/ipt_reference.py", "src/cascade_science/thf_reference.py",
                  "scripts/simulate_gpu.py", "external/tbg-ipt/src/sweep.py", atlas.CPU)
        current = {k: "same" for k in common} | {k: v[0] for k, v in atlas.VERSIONS.items()}
        prior = current | {atlas.RUN: atlas.VERSIONS[atlas.RUN][1]}
        atlas.checked_source(prior, current, "cpu")
        older = prior | {atlas.SAMPLING: atlas.VERSIONS[atlas.SAMPLING][1]}
        atlas.checked_source(older, current, "quarter")
        with self.assertRaises(ValueError):
            atlas.checked_source(older, current, "half")
        for changed in (atlas.RUN, atlas.CPU, "scripts/science_ipt_replay.py",
                        "external/tbg-ipt/src/sweep.py"):
            with self.assertRaises(ValueError):
                atlas.checked_source(prior | {changed: "unknown"}, current, "cpu")
        with self.assertRaises(ValueError):
            atlas.checked_source(prior, current | {atlas.RUN: "new edit"}, "cpu")


if __name__ == "__main__":
    unittest.main()
