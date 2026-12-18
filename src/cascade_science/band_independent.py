"""Positive rational band weights on the fermionic axis and their STM matches."""
from dataclasses import dataclass
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.integrate import quad
from scipy.optimize import OptimizeWarning, brentq, linprog

from .thermal_filter import instrument


@dataclass(frozen=True)
class Band:
    omega: np.ndarray
    side: int
    scale: float
    norm: float
    floor: float

    @property
    def coefficients(self):
        squared = self.omega**2
        roots = -squared
        difference = squared[None, :] - squared[:, None]
        np.fill_diagonal(difference, 1.)
        residue = self.norm / difference.prod(axis=1)
        if not self.side:
            return residue/self.omega, np.zeros_like(residue)
        floor = self.floor*self.scale**2*(roots+self.scale**2/4)
        return (residue*(roots*(roots+self.scale**2)+floor)/self.omega,
                residue*2*self.side*self.scale*roots)

    def kernel(self, energy):
        x = np.asarray(energy)
        numerator = (x**2*(x+self.side*self.scale)**2+self.floor*self.scale**2*(x**2+self.scale**2/4)
                     if self.side else 1.)
        return self.norm*numerator / (x[..., None]**2+self.omega**2).prod(axis=-1)

    def imaginary_axis(self, green):
        even, odd = self.coefficients
        # Both parts of 1/(i*omega - energy) carry a minus sign.
        return -np.asarray(green).imag @ even - np.asarray(green).real @ odd

    def far(self, edge):
        if self.side:
            ratio = self.scale/edge
            return (self.norm*((1+ratio)**2+self.floor*ratio**2*(1+ratio**2/4))
                    /edge**(2*len(self.omega)-4))
        return self.norm/edge**4


def make_band(omega, side=0, floor=0.):
    omega = np.asarray(omega, float)
    if (side not in (-1, 0, 1) or len(omega) not in ((4, 5) if side else (2,))
            or not np.isfinite(omega).all() or omega[0] <= 0 or np.any(np.diff(omega) <= 0)
            or floor < 0 or not np.isfinite(floor)):
        raise ValueError("Band requires distinct positive poles")
    scale = np.exp(np.log(omega[:4]).mean()) if side else 0.
    unit = Band(omega, side, scale, 1., floor)
    mass = quad(unit.kernel, -np.inf, np.inf, epsabs=1e-14, epsrel=1e-12)[0]
    return Band(omega, side, scale, 1./mass, floor)


@dataclass(frozen=True)
class Match:
    band: Band
    bias: np.ndarray
    weights: np.ndarray
    beta: float
    rms: float

    def observed(self, conductance):
        return np.asarray(conductance) @ self.weights

    def certificate(self, limit=128., step=.002, nodes=64):
        """Estimate sup mismatch on the whole axis, including analytic tails."""
        edge = float(np.abs(self.bias).max())
        amplitude = np.sqrt(2)*self.rms
        if limit <= max(60., edge+amplitude) or step <= 0:
            raise ValueError("Insufficient comparison domain")
        x = np.linspace(-limit, limit, 2*int(np.ceil(limit/step))+1)
        grid = step*np.arange(int(np.ceil((limit+edge)/step))+2)
        broadened = instrument(grid, self.beta, self.rms, nodes)
        matched = np.zeros_like(x)
        for bias, weight in zip(self.bias, self.weights, strict=True):
            if weight:
                matched += weight*np.interp(np.abs(x-bias), grid, broadened)
        exact = self.band.kernel(x)
        peak = float(np.max(np.abs(matched-exact)))
        thermal_d2 = self.beta**3 / 8
        even, odd = self.band.coefficients
        rational_d2 = 2*(np.hypot(even, odd) / self.band.omega**3).sum()
        mesh = (2*thermal_d2+rational_d2)*step**2/8
        width = np.pi/(2*self.beta*max(amplitude, 1.e-10))
        rho = min(2., width+np.sqrt(1+width**2))
        quadrature = 2*self.beta/(rho-1)*rho**(1-2*nodes)
        tail = max(self.band.far(limit), self.beta*np.exp(-self.beta*(limit-edge-amplitude)))
        band_peak = float(exact.max())
        bound = max(peak+mesh+quadrature, tail)
        # Integrate the analytic positive target to inventory leakage.
        leakage = {}
        for window in (36., 60.):
            mask = np.abs(x) >= window
            mass = sum(quad(self.band.kernel, a, b, epsabs=1e-12)[0]
                       for a, b in ((-np.inf, -window), (window, np.inf)))
            maximum = max(exact[mask].max(), self.band.kernel([-window, window]).max())
            pointwise = max(self.band.far(limit), float(maximum)+rational_d2*step**2/8)
            leakage[str(int(window))] = dict(fraction=mass, sup_per_mass=pointwise)
        return dict(bound=bound, sampled_error=peak, mesh=mesh, quadrature=quadrature, tail=tail,
                    peak=band_peak, peak_at=float(x[exact.argmax()]), accepted=bool(
                        bound <= min(.00030, .01*band_peak)), leakage=leakage, step=step,
                    limit=limit, nodes=nodes)


def match(band, bias, beta, rms, response=None, x=None):
    """Match a positive target by a normalized convex combination of instrument kernels."""
    bias = np.asarray(bias, float)
    if (bias.ndim != 1 or len(bias) < 2 or not np.isfinite(bias).all()
            or np.any(np.diff(bias) <= 0) or beta <= 0 or rms < 0):
        raise ValueError("Invalid bias, modulation or temperature")
    if x is None:
        x = np.r_[np.arange(-80., 80.001, .075), np.arange(-128., -80.), np.arange(81., 129.)]
    if response is None:
        response = instrument(x[:, None]-bias, beta, rms)
    constraints = np.c_[np.vstack((response, -response)), -np.ones(2*len(x))]
    target = band.kernel(x)
    with catch_warnings():
        filterwarnings("ignore", "Unrecognized options detected:.*threads", OptimizeWarning)
        res = linprog(np.r_[np.zeros(len(bias)), 1.], A_ub=constraints, b_ub=np.r_[target, -target],
                      A_eq=np.r_[np.ones(len(bias)), 0.][None, :], b_eq=[1.], method="highs",
                      options={"primal_feasibility_tolerance": 1.e-9, "dual_feasibility_tolerance": 1.e-9,
                               "threads": 1})
    if not res.success:
        raise ValueError(res.message)
    weights = np.maximum(res.x[:-1], 0.)
    return Match(band, bias, weights/weights.sum(), beta, rms)


def fwhm(beta, rms):
    return 2*brentq(lambda x: float(instrument(x, beta, rms)-instrument(0., beta, rms)/2), 0., 20.)


def blocked(gate, measured, models, valid):
    """Fit positive affine responses in five folds, with one removed gate at each boundary."""
    gate = np.asarray(gate)
    y = np.asarray(measured, float)
    valid = np.asarray(valid, bool)
    idx = np.arange(len(y))
    fit = {name: np.full_like(y, np.nan) for name in (*models, "mean", "trend", "interp")}
    summary = {name: [] for name in fit}
    within = np.zeros(len(y)-1, bool)
    for j, block in enumerate(np.split(idx, 5)):
        test = block[valid[block]]
        train = valid & ((idx < block[0]-1) | (idx > block[-1]+1))
        if len(test) == 0 or train.sum() < 3:
            raise ValueError("Insufficient comparable gate coverage")
        within[test[:-1][np.diff(test) == 1]] = True
        ym = y[train].mean()
        gains = {}
        for name, x in {**models, "trend": gate}.items():
            xm = x[train].mean()
            xc = x[train]-xm
            denominator = xc @ xc
            gain = xc @ (y[train]-ym)/denominator if denominator else 0.
            gains[name] = gain if name == "trend" else max(gain, 0.)
            fit[name][test] = ym+gains[name]*(x[test]-xm)
        fit["mean"][test] = ym
        fit["interp"][test] = np.interp(gate[test], gate[train], y[train])
        for name, pred in fit.items():
            res = pred[test]-y[test]
            dr = np.diff(res)[np.diff(test) == 1]
            summary[name].append(dict(block=j, train=int(train.sum()), test=len(test),
                                      rmse=float(np.sqrt(np.mean(res**2))), gain=gains.get(name),
                                      delta_rmse=float(np.sqrt(np.mean(dr**2))) if len(dr) else None))
    result = {}
    for name, pred in fit.items():
        res = pred-y
        result[name] = dict(rmse=float(np.sqrt(np.mean(res[valid]**2))),
                            delta_rmse=float(np.sqrt(np.mean(np.diff(res)[within]**2))),
                            blocks=summary[name])
    return result, fit
