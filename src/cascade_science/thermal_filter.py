"""Match a positive STM response to an observable on imaginary frequencies.

The design uses only the instrument and the sampling grid. With a nonnegative
spectral measure the uniform kernel mismatch times its mass bounds the error.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.special import beta as beta_function, betainc, expit


def instrument(x, beta, rms, nodes=64):
    """Normalized thermal derivative convolved with the first-harmonic lock-in response."""
    if beta <= 0 or rms < 0 or nodes < 2:
        raise ValueError("Invalid temperature or modulation")
    a = np.arange(1, nodes+1)*np.pi/(nodes+1)
    s = np.shape(x)
    flat = np.ravel(x)
    out = np.empty(len(flat))
    offsets = np.sqrt(2)*rms*np.cos(a)
    weights = np.sin(a)**2 * (2*beta/(nodes+1))
    for i in range(0, len(flat), 8192):
        sl = slice(i, i+8192)
        u = expit(-beta*abs(flat[sl, None]-offsets))
        out[sl] = (u*(1-u)) @ weights
    return out.reshape(s)


def poisson(x, omega):
    return omega / np.pi / (np.asarray(x)[..., None]**2 + omega**2)


def pairs(omega):
    """K_j=(w_{j+1} P_j - w_j P_{j+1})/(w_{j+1}-w_j) is positive and has unit mass."""
    d = np.diff(omega)
    b = np.zeros((len(d), len(omega)))
    i = np.arange(len(d))
    b[i, i], b[i, i+1] = omega[1:]/d, -omega[:-1]/d
    return b


def midpoint(green, beta, direct=2, euler=6):
    """Return -beta/pi G(beta/2) and a uniform truncation bound per unit spectral mass.

    At each energy x the Matsubara kernel is the Laplace transform of cos(x t).
    After the first direct terms the tail is geometric inside the integral.
    Expand 1/(1+q) = 1/2 sum [ (1-q)/2 ]^j, q = exp(-2 pi t / beta).
    """
    g = np.asarray(green)
    if direct < 0 or euler < 0 or direct+euler > g.shape[-1] or beta <= 0:
        raise ValueError("Invalid Euler cutoff or temperature")
    n = direct+euler
    coeff = (-1.)**np.arange(n)
    if euler:
        j = np.arange(euler)
        coeff[direct:] *= betainc(j+1, euler-j, .5)
    bound = beta / np.pi**2 * beta_function(direct+.5, euler+1) * 2.**(-euler)
    return (-g[..., :n].imag @ coeff)*(2/np.pi), bound


@dataclass(frozen=True)
class Response:
    beta: float
    rms: float
    bias: np.ndarray
    weights: np.ndarray
    omega: np.ndarray
    mixture: np.ndarray

    @property
    def coefficients(self):
        return self.mixture @ pairs(self.omega)

    def target(self, x):
        return poisson(x, self.omega) @ self.coefficients

    def imaginary(self, green):
        g = np.asarray(green)
        if g.shape[-1] < len(self.omega):
            raise ValueError("Measured frequency range too short")
        return (-g[..., :len(self.omega)].imag / np.pi) @ self.coefficients

    def check(self, limit=96., step=.001, nodes=64):
        """Uniform analytic bound including two meshes, the lock-in quadrature and tails.

        Evaluation of the bounds uses floating point. This is not interval arithmetic.
        """
        edge = float(max(abs(self.bias)))
        if limit <= edge + np.sqrt(2)*self.rms or step <= 0:
            raise ValueError("Unresolved domain")
        beta = self.beta
        # On the Bernstein ellipse |Im argument| <= pi/(2 beta),
        # the thermal derivative is analytic and its magnitude <= beta/2.
        width = np.pi/(2*beta*max(1.e-10, np.sqrt(2)*self.rms))
        rho = min(2., width + np.sqrt(1+width**2))
        gauss = 2*beta/(rho-1) * rho**(1-2*nodes)
        num = int(np.ceil((limit+edge)/step))+2
        abscissa = step * np.arange(num)
        values = instrument(abscissa, beta, self.rms, nodes)
        x = np.linspace(-limit, limit, 2*int(np.ceil(limit/step))+1)
        measured = np.zeros_like(x)
        for b, v in zip(self.bias, self.weights, strict=True):
            measured += v*np.interp(abs(x-b), abscissa, values)
        peak = float(abs(measured-self.target(x)).max())
        # Linear interpolation in the table above, then between comparison nodes.
        thermal = beta**3 / 8
        poiss = 2/np.pi * (abs(self.coefficients) @ self.omega**-3)
        mesh = (2*thermal+poiss)*step**2/8
        # Both functions are nonnegative. Target decreases on the positive axis.
        far = max(self.target(limit), beta*np.exp(-beta*(limit-edge-np.sqrt(2)*self.rms)))
        return dict(peak=peak, mesh=mesh, quadrature=gauss, tail=far,
                    bound=max(peak+gauss+mesh, far), step=step, limit=limit, nodes=nodes)


def design(bias, beta, rms=1., height=.13, count=6):
    """Minimize the largest sampled error with positive unit-mass mixtures on both sides."""
    bias = np.asarray(bias, float)
    if (bias.ndim != 1 or len(bias) < 2 or not np.all(np.isfinite(bias))
            or not np.all(np.diff(bias) > 0) or beta <= 0 or rms < 0 or count < 1):
        raise ValueError("Unexpected modulation, bias or temperature")
    omega = np.pi*(2*np.arange(count+1)+1) / beta
    basis = pairs(omega)
    x = np.r_[np.arange(-40, 40.001, .05), np.arange(-80, -40), np.arange(41, 81)]
    a = instrument(x[:, None]-bias, beta, rms)
    b = poisson(x, omega) @ basis.T
    block = np.c_[a, -b]
    constraints = np.c_[np.vstack((block, -block)), -np.ones(2*len(x))]
    eq = np.zeros((3, constraints.shape[1]))
    eq[0, :len(bias)] = 1.
    eq[1, len(bias):-1] = 1.
    eq[2, len(bias):-1] = basis @ poisson(0., omega)
    res = linprog(np.r_[np.zeros(block.shape[1]), 1.], A_ub=constraints,
                  b_ub=np.zeros(len(constraints)), A_eq=eq, b_eq=[1., 1., height],
                  method="highs", options={"primal_feasibility_tolerance": 1e-9,
                                          "dual_feasibility_tolerance": 1e-9})
    if not res.success:
        raise ValueError(res.message)
    def normalized(v):
        v = np.maximum(0., v)
        return v/v.sum()
    return Response(beta, rms, bias, normalized(res.x[:len(bias)]), omega,
                    normalized(res.x[len(bias):-1]))
