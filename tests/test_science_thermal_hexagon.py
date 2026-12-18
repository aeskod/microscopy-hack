import unittest

import numpy as np
from scipy.special import roots_legendre

from cascade_science.bath import bath_second, time_bath
from cascade_science.thermal_hexagon import ThermalHexagon
from cascade_science.thf_reference import Lattice, Model, hamiltonian


class ThermalHexagonTest(unittest.TestCase):
    def test_third_coefficient(self):
        p = Model()
        lat = ThermalHexagon(p, 96)
        y, w = roots_legendre(36)
        x = .5*(1+y[:, None])
        k = 2*1.703*np.sin(np.deg2rad(p.theta)/2)*x*(np.sqrt(3)+1j*y)/2
        weights = .25*np.outer(w, w)*x
        dense = Lattice(hamiltonian(p, np.r_[k.ravel(), -k.ravel()]),
                        np.tile(weights.ravel(), 2), reduce=False)
        self.assertAlmostEqual(lat.area, 1., places=12)
        self.assertAlmostEqual(lat.variance, dense.variance, places=9)
        self.assertAlmostEqual(lat.bath_moment, bath_second(dense), places=8)
        self.assertAlmostEqual(lat.bath_moment, bath_second(lat), places=8)

    def test_imaginary_time_table(self):
        p = Model()
        z = 1j*(2*np.arange(256)+1)*np.pi
        sigma = 1200/(z-12.)
        for gamma in (0., 1.):
            baths = []
            for lat in (ThermalHexagon(p, 120), ThermalHexagon(p, 240, reduced=False)):
                bath, gf, gc, stats = time_bath(lat, 1., 12., gamma, 4., sigma, 1200., 4096)
                self.assertLess(stats["bath_mass_error"], 1.e-9)
                self.assertTrue(np.all(bath > 0.))
                baths.append(np.r_[bath, gf, gc])
            np.testing.assert_allclose(*baths, atol=1.e-6, rtol=2.e-9)
