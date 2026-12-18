"""Run with python -m unittest discover -s tests -p cuda86_tests.py -v."""
import unittest

import numpy as np
from cascade_hunters._pseudo_set import PROFILES, params_for
from cascade_hunters._pseudoexp import TheoryCascade
from scripts.cuda86_data import compatible, measure, relative
from scripts.cuda86_score import errors, metrics, snap
from scripts.cuda86_train import orders


class Cuda86Tests(unittest.TestCase):
    def test_support(self):
        self.assertTrue(compatible(np.array([0., .1, .4])))
        self.assertFalse(compatible(np.array([0., .1, .5])))
        self.assertFalse(compatible(np.array([.1, .2, .3])))

    def test_paired_noise(self):
        w, nu = np.linspace(-300, 300, 2401), np.arange(-40, 41)/10
        af = np.exp(-((w[None, :]-nu[:, None])/15)**2)
        rng = np.random.default_rng([80331, 4, 2, 1, 3])
        p = params_for(PROFILES["mixed"], 1., rng, jitter=(.7, 1.3))
        state = rng.bit_generator.state
        fft, didv, audit = measure(TheoryCascade(w, nu, af, af, {}), p, state)
        twin = measure(TheoryCascade(w, nu, af, af, {}), p, state)
        other = measure(TheoryCascade(w, nu, af**2, af, {}), p, state)
        self.assertEqual(fft.shape, (188, 57))
        self.assertEqual(audit, other[2])
        self.assertEqual(audit, twin[2])
        np.testing.assert_array_equal(fft, twin[0])
        np.testing.assert_array_equal(didv, twin[1])
        self.assertFalse(np.array_equal(fft, other[0]))

    def test_snap_and_score(self):
        grid = np.array([[1., 4., .7], [1.02, 5., .7], [1., 4., .8]])
        pred = np.array([[1.001, 4., .70], [1.02, 5., .7], [1., 4., .79]])
        idx = snap(pred, grid)
        np.testing.assert_array_equal(idx, [0, 1, 2])
        rows = [dict(id=l, group=0, level=l) for l in ("easy", "medium", "hard")]
        m = metrics(pred, idx, grid, rows)
        self.assertEqual((m["exact"], m["near"]), (1, 2))
        self.assertAlmostEqual(m["score"], .5)
        # Missing grid corner must snap to an actual row.
        self.assertEqual(snap(np.array([[1.02, 5., .8]]), grid)[0], 1)

    def test_scale_and_pooling(self):
        self.assertAlmostEqual(errors(np.array([[.1, 6., .2]]))["nmae"], 100.)
        self.assertAlmostEqual(relative([dict(x_ref2=9, x_err2=1), dict(x_ref2=7, x_err2=3)], "x"), .5)

    def test_batch_plan(self):
        x = orders(17, 4128, 3648)
        self.assertEqual(x.shape, (40, 3648))
        np.testing.assert_array_equal(x, orders(17, 4128, 4128)[:, :3648])
        self.assertEqual(len(np.unique(x)), 4128)
        self.assertTrue(all(len(np.unique(row)) == 3648 for row in x))
        self.assertFalse(np.array_equal(x, orders(43, 4128, 3648)))
