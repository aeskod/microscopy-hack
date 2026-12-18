"""Research k quadrature for all five scalar lmf observables on a real energy grid."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .radial import _nodes
from .thf_reference import mesh


def nodes(model, *, order=None, length=None):
    """Construct either a continuous angular rule or the entire upstream triangular mesh."""
    if (order is None) == (length is None):
        raise ValueError("Choose exactly one measure")
    radius = 2*1.703*np.sin(np.deg2rad(model.theta)/2)
    if (not np.isfinite(list(vars(model).values())).all() or not 0 < model.theta < 180
            or (order is not None and (type(order) is not int or not 4 <= order <= 8192))
            or (length is not None and (type(length) is not int or not 1 <= length <= 512))):
        raise ValueError("Invalid material, order or length")
    if order is not None:
        rho, w, t, moments = _nodes(order)
        cos = np.zeros_like(t)
    else:
        z, w = mesh(model, length)
        rho = abs(z)/radius
        t = np.zeros_like(rho)
        cos = np.divide(z**3, abs(z)**3, out=np.zeros_like(z), where=rho != 0).real
        moments = np.stack([cos**k for k in range(0, 8, 2)])
    r = rho*radius
    g = np.exp(-.5*(model.lam*4*np.pi/3*rho)**2)
    values = np.vstack([w, t, moments, model.gamma*g, model.prime*r*g, (model.velocity*r)**2, cos])
    if (not np.isfinite(values).all() or abs(w@moments[0]-1.) > 1.e-10 or not np.all(w > 0.)):
        raise ValueError("Invalid k rule")
    return np.ascontiguousarray(values, dtype=np.float64)


def channels(z):
    """Order as in tunneling.local, with Euclidean normalization of f-c interference."""
    f, a, e, mx, af = z.T
    return np.column_stack([f, a, np.sqrt(2.)*af, e+mx, e-mx])


@lru_cache(maxsize=8)
def kernel(device):
    import cupy as cp
    return cp.RawKernel(Path(__file__).with_name("radial_cuda.cu").read_text(), "sectors",
                        options=("--std=c++17",))


class Integrator:
    def __init__(self, model, *, order=None, length=None):
        import cupy as cp
        self.model = model
        self.device = cp.cuda.Device().id
        self.rule = cp.asarray(nodes(model, order=order, length=length))
        self.angular = order is not None
        self.order, self.length = order, length
        self.n = self.rule.shape[1]
        self.calls = 0
        self.energies = 0

    def traces(self, f, c):
        import cupy as cp
        a, b = [np.ascontiguousarray(x, dtype=np.complex128) for x in (f, c)]
        if (cp.cuda.Device().id != self.device or a.ndim != 1 or b.shape != a.shape or not 0 < len(a) < 2**25
                or not np.isfinite([a, b]).all() or min(a.imag.min(), b.imag.min()) <= 0):
            raise ValueError("Expected paired retarded arguments on the original device")
        result = cp.empty((len(a), 5), dtype=cp.complex128)
        kernel(self.device)(((len(a)+3)//4,), (128,),
                            (self.rule, np.int32(self.n), np.int32(self.angular), np.float64(self.model.m),
                             cp.asarray(a), cp.asarray(b), np.int32(len(a)), result))
        z = result.get()
        self.calls += 1
        self.energies += len(a)
        if not np.isfinite(z).all() or np.max(z[:, :3].imag) > 1.e-10:
            raise ArithmeticError("Invalid result of k integration")
        return z

    def green(self, f, c):
        z = self.traces(f, c)
        return z[:, 0], (z[:, 1]+z[:, 2])/2


def density(a, e, f, mx, af):
    dm = np.diag(np.repeat([a, e, f], 4)).astype(complex)
    i = np.arange(4)
    dm[i+4, (i ^ 1)+4] = mx
    dm[i, i+8] = dm[i+8, i] = af
    return dm


class RealLattice:
    """Compatibility adapter for the upstream lmf solver. No inter-run workspace cache."""

    def __init__(self, integrator, w, beta, gc):
        self.rule = integrator
        self.w = np.asarray(w, float)
        if (self.w.ndim != 1 or len(w) < 3 or not np.all(np.isfinite(self.w)) or not w[0] < 0 < w[-1]
                or not np.allclose(np.diff(w), w[1]-w[0], atol=1.e-12, rtol=1.e-12)
                or not np.isfinite([beta, gc]).all() or min(beta, gc, w[1]-w[0]) <= 0):
            raise ValueError("Invalid real frequency grid")
        self.beta, self.gc = beta, gc
        self.tail = gc/(-np.pi*w[0])
        self.fdw = -.5*(1-np.tanh(.5*beta*w))*(w[1]-w[0])/np.pi

    def green_sum(self, mu, sig, Hmf, n, full_c=True, hk_extra=None):
        h = np.asarray(Hmf)
        if h.shape == (12, 12):
            a, f = h[0, 0].real, h[8, 8].real
            if not np.allclose(h, np.diag([a]*8+[f]*4), rtol=0, atol=1.e-12):
                raise ValueError("Requires scalar mean fields")
        elif h.shape == (4,):
            a, e, f, af = h
            if a != e or af != 0 or np.iscomplexobj(h):
                raise ValueError("Requires scalar mean fields")
        else:
            raise ValueError("Unexpected mean field")
        if hk_extra is not None or np.shape(sig) != self.w.shape:
            raise ValueError("No momentum-dependent Fock potential")
        z = self.w+mu
        fields = self.rule.traces(z-f-7*self.rule.model.u*n-sig, z-a+1j*self.gc)
        nf, na, ne, mx, hybrid = self.fdw @ fields.imag
        na += self.tail
        ne += self.tail
        result = dict(dm=density(na, ne, nf, mx, hybrid), nf=nf, nu=8*(nf+na+ne)-12,
                      Gf=fields[:, 0].copy())
        if full_c:
            result["Gloc"] = np.repeat(fields[:, [1, 2, 0]], 4, axis=1)
        return result
