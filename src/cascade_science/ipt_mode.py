"""Low-cancellation atomic and lattice derivatives for nearly singular IPT branches."""
import numpy as np
from scipy.special import expit, logsumexp

from .ipt_reference import atom
from .ipt_response import Differential


def atomic_slope(z, beta, u, mu, flavors=8):
    """d/dmu of atomic variance divided by the dynamic self energy.

    The two sectors contributing to transition j have relative weight
    exp(-beta*e_j). Differentiate their combined probability, then subtract
    the mean logarithmic derivative for each of the two normalizations.
    """
    if beta <= 0 or u <= 0 or flavors < 2:
        raise ValueError("Expected positive U and temperature, at least two flavors")
    e, lw = atom(beta, u, mu, flavors)
    p = np.exp(lw-logsumexp(lw))
    g = 1/(np.asarray(z)[..., None]-e)
    dl = beta*(np.arange(flavors)+expit(-beta*e))
    dl -= p@dl
    i, j = np.triu_indices(flavors, 1)
    lr = lw[i]+lw[j]+2*np.log(j-i)
    r = np.exp(lr-logsumexp(lr))
    dlr = dl[i]+dl[j]
    dlr -= r@dlr
    a, da = g@p, (g*(dl-g))@p
    two = g[..., i]*g[..., j]
    b, db = two@r, (two*(dlr-g[..., i]-g[..., j]))@r
    return (da-(a/b)*db)/b


class ModeDerivative(Differential):
    """As in Differential, with an analytic atom and fourth-order lattice differences."""

    def __init__(self, eq, step=.001):
        if not 1.e-6 < step <= .005:
            raise ValueError("Unexpected fourth-order step")
        self.eq = eq
        q = eq.problem
        g, s = q.grid, eq.state
        self.atom = atomic_slope(g.z, g.beta, q.model.u, eq.mu)
        self.gt = g.tau(eq.g0, -s.mt, s.mt**2+q.lattice.variance)
        h = step*g.z.imag

        def lattice(df, dc):
            def pair(a):
                return (np.asarray(q.lattice.green(eq.f+a*df, eq.c+a*dc))
                        -np.asarray(q.lattice.green(eq.f-a*df, eq.c-a*dc)))
            return (8*pair(1.)-pair(2.))/(12*h)

        self.df, self.dc = lattice(h, 0.), lattice(0., h)
