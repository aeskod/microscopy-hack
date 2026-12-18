"""Local, momentum-independent tunneling channels of the symmetric THF model.

For a rotationally invariant momentum sum the positive spectral matrix contains
two equivalent real two-by-two blocks and two scalars. The off-diagonal factor
sqrt(2) makes the Euclidean inner product equal to the matrix trace pairing.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, nnls


ROOT_TWO = np.sqrt(2.)
PH = np.array([1., -1., -1., 1., -1., 1.])


def reflect(x):
    """Action on the five invariant components under nu,E -> -nu,-E."""
    x = np.asarray(x)
    if x.shape[-1] != 5:
        raise ValueError("Expected five components")
    return x[..., [0, 1, 2, 4, 3]] * np.array([1., 1., -1., 1., 1.])


def matrix(v):
    """Reconstruct the one-valley six-by-six local response."""
    v = np.asarray(v)
    if v.shape[-1] != 5:
        raise ValueError("Expected five components")
    m = np.zeros(v.shape[:-1]+(6, 6), dtype=np.result_type(v.dtype, float))
    m[..., 0, 0] = m[..., 1, 1] = v[..., 0]
    m[..., 2, 2] = m[..., 3, 3] = v[..., 1]
    m[..., 0, 2] = m[..., 2, 0] = m[..., 1, 3] = m[..., 3, 1] = v[..., 2]/ROOT_TWO
    m[..., 4, 4] = m[..., 5, 5] = (v[..., 3]+v[..., 4])/2
    m[..., 4, 5] = m[..., 5, 4] = (v[..., 3]-v[..., 4])/2
    return m


def fixed(r=.1):
    """A_f + r A_c including both valleys, on one spin."""
    return np.array([4., 4*r, 0., 2*r, 2*r])


def local(lat, zf, zc, *, check=True):
    """Sum spectral Green matrices. One representative per orbit suffices for invariant entries."""
    zf, zc = np.asarray(zf), np.asarray(zc)
    if zf.ndim != 1 or zf.shape != zc.shape or not np.isfinite([zf, zc]).all():
        raise ValueError("Require two finite energy vectors")
    chunks = []
    step = max(1, 32768//len(lat.weights))
    for i in range(0, len(zf), step):
        a, b = zf[i:i+step], zc[i:i+step]
        diagonal = np.column_stack([a, a, b, b, b, b])
        modes = diagonal[:, None, :, None]*np.eye(6)-lat.h
        g = np.einsum("k,ikmn->imn", lat.weights, np.linalg.inv(modes))
        avg = (g+g.transpose(0, 2, 1))/2
        f, c = (g[:, 0, 0]+g[:, 1, 1])/2, (g[:, 2, 2]+g[:, 3, 3])/2
        cross = (avg[:, 0, 2]+avg[:, 1, 3])/ROOT_TWO
        outer = (g[:, 4, 4]+g[:, 5, 5])/2
        v = np.array([f, c, cross, outer+avg[:, 4, 5], outer-avg[:, 4, 5]]).T
        if check and not np.allclose(g, matrix(v), rtol=1.e-9, atol=5.e-12):
            raise ArithmeticError("Full symmetry sum required for this matrix")
        chunks.append(v)
    return np.concatenate(chunks)


def shape(x):
    """Centered, unit Euclidean norm along the bias axis. Positive gains cancel."""
    x = np.asarray(x, float)
    y = x-x.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(y, axis=-1, keepdims=True)
    if not np.isfinite(y).all() or np.min(norm) <= 1.e-14:
        raise ValueError("Undefined shape for a constant or missing spectrum")
    return y/norm


def common_shape(x, z):
    """Exact pointwise minimum mean squared distance over all common unit shapes."""
    left, right = shape(x), shape(z)
    if left.shape != right.shape:
        raise ValueError("Bias samples must coincide")
    return np.maximum(0., 2-np.linalg.norm(left+right, axis=-1))


def positive(v):
    """Projection on S^2_+ x R_+ x R_+ in the Frobenius norm."""
    a, b, c, d, e = v
    vals, vecs = np.linalg.eigh([[a, c/ROOT_TWO], [c/ROOT_TWO, b]])
    m = (vecs*np.maximum(0., vals)) @ vecs.T
    return np.array([m[0, 0], m[1, 1], ROOT_TWO*m[0, 1], max(0., d), max(0., e)])


@dataclass(frozen=True)
class Fit:
    weights: np.ndarray
    intercept: np.ndarray
    relative_gap: float
    ratio: float

    def predict(self, x):
        return x @ self.weights+self.intercept


def cone_fit(x, y, constraint="coherent", profile=False):
    """Fit a gate-independent response, globally or after subtracting the training profile.

    The two-by-two PSD cone is self-dual. We verify a primal-dual objective gap
    and allow unconstrained signed coefficients only as an optimistic control.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (x.shape != y.shape+(5,) or y.ndim not in (1, 2) or not np.isfinite(x).all()
            or not np.isfinite(y).all()):
        raise ValueError("Invalid design or observation")
    axes = 0 if profile else tuple(range(y.ndim))
    x0, y0 = x.mean(axis=axes), y.mean(axis=axes)
    u, v = (x-x0).reshape(-1, 5), (y-y0).ravel()
    scale, norm = np.linalg.norm(u, 2), np.linalg.norm(v)
    if scale == 0 or norm == 0:
        return Fit(np.zeros(5), y0, 0., 0.)
    u, v = u/scale, v/norm
    if constraint == "fixed":
        a = u @ fixed()
        w = fixed() * (max(0., a @ v / (a @ a)) if a @ a else 0.)
        gap = 0.
    elif constraint == "incoherent":
        idx = [0, 1, 3, 4]
        w = np.zeros(5)
        w[idx] = nnls(u[:, idx], v)[0]
        gap = 0.
    elif constraint == "free":
        w = np.linalg.lstsq(u, v, rcond=1.e-12)[0]
        gap = 0.
    elif constraint == "coherent":
        h, b = u.T @ u, u.T @ v
        lower = np.linalg.eigvalsh(h)[0]
        if lower <= 1.e-13:
            raise ArithmeticError("Insufficient rank for an unregularized dual bound")

        def defect(t):
            return t-positive(t+b-h @ t)

        def verify(t):
            t = positive(t)
            g = h @ t-b
            dual = positive(g)
            err = g-dual
            # Complementarity plus quadratic primal/dual residual, relative to ||v||^2/2.
            return t, abs(2*t @ dual)+err @ np.linalg.solve(h, err)

        w, gap = verify(np.linalg.solve(h, b))
        if gap > 1.e-10:
            z = w.copy()
            momentum = 1.
            for j in range(10000):
                proposed = positive(z+b-h @ z)
                factor = (1+np.sqrt(1+4*momentum**2))/2
                z = proposed+(momentum-1)/factor*(proposed-w)
                w, momentum = proposed, factor
                if j in (10, 80, 400, 1200, 4000, 9999):
                    trial = least_squares(defect, w, xtol=1.e-13, ftol=1.e-13, gtol=1.e-13,
                                          max_nfev=300, diff_step=1.e-6)
                    best, gap = verify(trial.x)
                    if gap <= 1.e-8:
                        w = best
                        break
            else:
                raise ArithmeticError(f"Unresolved PSD fit, relative gap {gap}")
    else:
        raise ValueError("Unknown channel model")
    ratio = np.linalg.norm(v-u @ w)**2
    weights = w*norm/scale
    return Fit(weights, y0-x0 @ weights, gap, ratio)
