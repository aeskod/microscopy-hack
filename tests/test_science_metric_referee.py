import unittest

import numpy as np

from science_ipt_metric_referee import boxed, branch_paths, features, fixed, status


def row(x, source):
    return dict(mu_c=x, nf=0., midpoint=0., src=source)


class MetricRefereeTests(unittest.TestCase):
    def test_symmetric_roots_allow_genuine_distinct_branches(self):
        rows = [[row(0., "atlas_forward"), row(10., "atlas_reverse")],
                [row(10.1, "atlas_reverse"), row(.1, "atlas_forward")],
                [row(.2, "atlas_forward"), row(10.2, "atlas_reverse")]]
        expected = {(0, 1, 0), (1, 0, 1)}
        self.assertEqual(len(list(branch_paths(rows, "all"))), 8)
        for mode in ("graph", "source"):
            self.assertEqual({i for i, _ in branch_paths(rows, mode)}, expected)
        rev = {i[::-1] for i, _ in branch_paths(rows[::-1], "graph")}
        self.assertEqual(rev, expected)

    def test_generalized_weight_can_recover_only_by_emphasizing_one_node(self):
        obs = np.zeros((5, 3))
        a = np.ones((5, 3))
        a[0] = 0.
        b = np.full((1, 5, 3), .5)
        self.assertEqual(status([fixed(a, b, obs, "channel")["margin"]]), "excluded")
        self.assertEqual(status([fixed(a, b, obs, "site")["margin"]]), "recovered")
        self.assertEqual(status([fixed(a, a[None], obs, "contrast")["margin"]]), "boundary")

    def test_nonzero_box_can_rescue_candidate(self):
        a = np.full((5, 3), 1.)
        b = np.full((1, 5, 3), .5)
        lo = np.zeros_like(a)
        self.assertEqual(status([boxed(a, b, lo, lo)["margin"]]), "excluded")
        trial = boxed(a, b, lo, a)
        self.assertEqual(status([trial["margin"]]), "recovered")
        self.assertTrue(np.all(np.asarray(trial["point"]) <= a))

    def test_contrasts_remove_offset_and_linear_trend(self):
        offset = np.broadcast_to([2., 3., 4.], (5, 3))
        line = np.arange(5)[:, None]*offset
        np.testing.assert_allclose(features(offset)[15:], 0.)
        np.testing.assert_allclose(features(line)[27:], 0.)


if __name__ == "__main__":
    unittest.main()
