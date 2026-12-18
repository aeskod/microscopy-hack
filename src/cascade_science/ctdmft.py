"""Exploratory CT-HYB DMFT iteration on the imaginary axis.

The causal projection is a noise regularizer for Matsubara sums. None of
the fitted real poles should be read as a measured real-frequency spectrum.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from .bath import hybridization, time_bath
from .cthyb import simulate
from .ipt_reference import Matsubara, moment, pair_min


def project(z, level, weight, delta, green, support=500., spacing=1., stride=1):
    """Fit the Dyson equation multiplied by G, with exact static and 1/z moments."""
    if weight < 0 or spacing <= 0 or support < 100 or stride < 1:
        raise ValueError("Invalid self-energy model")
    if weight == 0:
        return np.zeros_like(z, dtype=complex)
    x = np.r_[np.arange(spacing, 60., spacing), np.geomspace(60., support, 45)]
    poles = np.r_[-x[::-1], 0., x]
    fit = slice(0, len(green), stride)
    y = z[fit]+level-delta[fit]
    kernel = weight / (z[fit, None]-poles)
    # First-order uncertainty of G times the inverse a priori local propagator.
    scale = 1 / np.maximum(abs(y), 1.)
    m = kernel * (green[fit]*scale)[:, None]
    b = (y*green[fit]-1)*scale
    design = np.vstack((m.real, m.imag, np.ones(len(poles))))
    rhs = np.r_[b.real, b.imag, 1.]
    coeff, _ = nnls(design, rhs, maxiter=3000)
    coeff /= coeff.sum()
    live = coeff > 0
    sigma = (weight / (z[:, None] - poles[live])) @ coeff[live]
    return sigma


@dataclass
class Medium:
    mu_f: float
    mu_c: float
    delta: np.ndarray
    bath: np.ndarray


def initial(lat, grid, gamma, mu_f, mu_c, level, sigma, mass, intervals):
    bath, _, _, _ = time_bath(lat, grid.beta, mu_c, gamma, level, sigma, mass, intervals)
    delta = hybridization(lat, grid.z, mu_c, gamma, level, sigma)[0]
    return Medium(mu_f, mu_c, delta, bath)


def iterate(p, lat, grid: Matsubara, gamma, nu, medium, *, alpha, options, projection,
            fixed=False, symmetric=False, enforce=False):
    """One stochastic step. Convergence is assessed separately on frozen inputs."""
    mu_f, mu_c, delta = medium.mu_f, medium.mu_c, medium.delta
    u, z, beta = p.u, grid.z, grid.beta
    est = simulate(beta, u, mu_f, medium.bath, **options)
    avg = est.samples.mean(axis=1)
    n, d, order = avg.mean(axis=0)
    en, ed = avg.std(axis=0, ddof=1)[:2]/np.sqrt(len(avg))
    g = est.green.mean(axis=1)
    obs = g.mean(axis=0)
    if symmetric:
        if nu or mu_c or mu_f:
            raise ValueError("Particle-hole symmetry requires nu=mu_c=mu_f=0")
        obs = 1j*obs.imag
        # Average n_i n_j and its particle-hole image.
        d, n = d-n+.5, .5
    vf = 8*n-4
    level = mu_f-7*u*vf/8
    mass = moment(n, d, u)
    if enforce:
        from .impurity_projection import constrained
        fit = constrained(grid, mu_f, u, delta, obs, n, d, **projection)
        if not fit.accepted:
            raise ArithmeticError("Equal-time constraints unresolved")
        sigma = fit.sigma
    else:
        sigma = project(z, level, mass, delta, obs, **projection)
    if symmetric:
        sigma = 1j*sigma.imag
    inv = z + level - sigma
    fitted = 1/(inv-delta)
    out, gf, gc = hybridization(lat, z, mu_c, gamma, level, sigma)
    vc = 16*grid.trace(gc)
    k = 2*p.w-p.v
    r_h = mu_c+k*vf+(p.v-p.w)*nu-mu_f
    r_n = vf+vc-nu
    # Two-variable damped quasi-Newton preconditioner. The f derivative
    # is the variance of the TIME-AVERAGED charge, not its equal-time variance.
    a = max(beta*(est.charge2.mean()-(8*avg[:, 0].mean())**2), 1e-6)

    def conduction(x):
        return 16*grid.trace(lat.green(inv, z+x+1j*gamma)[1])
    b = (conduction(mu_c+.01)-conduction(mu_c-.01))/.02
    if b <= 0:
        raise ArithmeticError("Nonmonotone projected c occupation")
    jac = a+b-k*a*b
    df = np.clip((b*r_h-r_n) / max(jac, .2*(a+b)), -6., 6.)
    dc = np.clip(-r_h + (1-k*a)*df, -10., 10.)
    if symmetric:
        df, dc = 0., 0.
    bath, _, _, checks = time_bath(lat, beta, mu_c, gamma, level, sigma, mass, len(medium.bath)-1)
    error = fitted[:len(obs)]-obs
    noise = np.sqrt(np.mean(abs(g-g.mean(axis=0))**2, axis=0)/(len(g)-1))
    row = dict(mu_f=mu_f, mu_c=mu_c, vf=vf, vc=vc, n=n, pair=d, margin=d-pair_min(n),
               se_n=en, se_pair=ed, order=order, cap=est.max_order, a=a, b=b, jac=jac, df=df, dc=dc,
               dcharge=r_n, dhartree=r_h, ddelta=abs(out-delta).max(),
               dnf_proj=grid.occ(fitted)-n, dnf_lat=grid.occ(gf)-n,
               dgreen=abs(obs-gf[:len(obs)]).max(), rms_fit=np.sqrt(np.mean(abs(error)**2)),
               noise=np.sqrt(np.mean(noise**2)), dg0=abs(error[0]), noise0=noise[0],
               g0_re=obs[0].real, g0_im=obs[0].imag, s0_re=sigma[0].real, s0_im=sigma[0].imag,
               low_error=checks["low_error"], bath_min=checks["min_bath"])
    if fixed:
        return medium, row, est, out, bath, obs-gf[:len(obs)]
    new = Medium(mu_f+alpha*df, mu_c+alpha*dc, delta+alpha*(out-delta),
                 medium.bath+alpha*(bath-medium.bath))
    return new, row, est, out, bath, obs-gf[:len(obs)]
