import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import digamma

from science_ipt_charge_blind import DenseTrace, frequencies, static_charge
from cascade_science.thf_reference import Model


class ChargeBlindTests(unittest.TestCase):
    def test_static_hartree_charge(self):
        model = Model(w=44, v=49)
        nu, vf, mc = 2.9, 2.1, 22.
        vc = nu - vf
        mf = mc + model.w*vf + (model.v-model.w)*vc
        self.assertAlmostEqual(static_charge(nu, mf, mc, model), vc)

    def test_damped_charge_and_midpoint(self):
        beta, gamma, mu, level = .8, 1., 7., -1.3
        dense = DenseTrace(np.zeros((1, 6, 6)), np.ones(1), beta, gamma)
        z = frequencies(beta, 1024)
        gf, gc = dense.trace(z+level, z+mu+1j*gamma).T
        moments = dense.moments(level, mu, 0.)
        occ = .5 + digamma(.5 + beta*(gamma+1j*mu)/(2*np.pi)).imag/np.pi
        self.assertAlmostEqual(dense.c_charge(gc, moments), 16*(occ-.5), places=10)
        self.assertAlmostEqual(dense.midpoint(gf, moments[0]),
                               beta/(2*np.pi*np.cosh(beta*level/2)), places=10)

        def spectral_integrand(omega):
            kernel = np.exp(-np.logaddexp(beta*omega/2, -beta*omega/2))
            return beta * kernel * gamma / (np.pi**2 * ((omega+mu)**2+gamma**2))

        target, _ = quad(spectral_integrand, -np.inf, np.inf, epsabs=1e-11)
        self.assertAlmostEqual(dense.midpoint(gc, moments[2], moments[1]), target, places=10)


if __name__ == "__main__":
    unittest.main()
