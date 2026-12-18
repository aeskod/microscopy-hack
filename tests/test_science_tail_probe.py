import unittest

import numpy as np

from cascade_science.tail_probe import Shell, auxiliary, probe, spectra, stieltjes


class TailProbeTests(unittest.TestCase):
    def test_rotation_and_particle_hole(self):
        q = Shell(3, 2., .64, 64., (.65, 64.), (.41, 1/64))
        v, e, t, w = q.chain()
        z = np.array([-.3, 4., 17., 64.])+1j
        np.testing.assert_allclose(v*v/(z-e-w*w/(z-t)), q.delta(z), atol=1.e-14)
        rev = Shell(3, 2., -.64, 64., (-64., -.65), (1/64, .41))
        a, b = probe(q), probe(rev, "fock")
        self.assertAlmostEqual(a["n"]+b["n"], 1., 12)
        self.assertAlmostEqual(a["pair"]+1-2*a["n"], b["pair"], 12)
        for key in ("direct", "target", "sigma", "ipt", "ipt_target", "conv"):
            self.assertAlmostEqual(a["plus_"+key], b["minus_"+key], 9)
            self.assertAlmostEqual(a["minus_"+key], b["plus_"+key], 9)
        self.assertLess(a["eom"], 1.e-11)

    def test_moving_levels(self):
        for k in [2, 3]:
            last = None
            for r in [64, 128, 256]:
                row = probe(Shell(k, 2., .39, r, (r, -r), (1/r, 1/r)))
                err = max(abs(row[k]) for k in ("plus_error", "minus_error",
                                                "plus_ipt_error", "minus_ipt_error"))
                if last is not None:
                    self.assertLess(err, .6*last)
                last = err
                for side in ["minus", "plus"]:
                    self.assertLess(row[side+"_quad"], 5.e-9)
                    self.assertLess(abs(row[side+"_residue"]), 1.e-9)
                    gap = row[side+"_target"]-row[side+"_ipt_target"]
                    if k == 2:
                        self.assertAlmostEqual(gap, 0., 12)
                    else:
                        self.assertGreater(gap, .1)

    def test_schur_identity_and_control(self):
        q = Shell(4, 2., -.8, 64., (.1, -.5), (.4, .1))
        z = np.array([.1j, -.8+1j, -.4+.05j, 5.+.5j])
        n, _, c, e, p, b = spectra(q)
        g, comp = stieltjes(z, e, p, b)
        direct = z-(q.n-1)*(n-.5)+q.mu-q.delta(z)-1/g
        np.testing.assert_allclose(direct+direct**2*g, comp, atol=5.e-12)
        self.assertAlmostEqual(c, b.sum(), 12)
        _, _, w = auxiliary(q, n)
        self.assertAlmostEqual(w.sum(), 1., 14)
        row = probe(q)
        for side in ("plus", "minus"):
            self.assertLess(abs(row[side+"_sigma"]), 1.e-10)
            self.assertLess(abs(row[side+"_ipt"]), 1.e-10)
        with self.assertRaises(ValueError):
            Shell(8, 2., 0., 64., (.1, -.5), (0., -.1))
        with self.assertRaises(ValueError):
            probe(q, nodes=31)


if __name__ == "__main__":
    unittest.main()
