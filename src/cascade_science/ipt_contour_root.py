"""Complete static and dynamic IPT equations on a horizontal contour.

The four outer unknowns are the f charge, c shift, auxiliary shift and
the mass of the dynamical self-energy in units of U**2.
"""
from dataclasses import dataclass

import numpy as np

from .ipt_contour import Dynamic
from .ipt_reference import moment, pair_min


class Edges:
    """Weighted Laurent continuation of both ends, with known first coefficients.

    Used only for integrals outside a finite window. The polynomial is a
    numerical approximation, with no assumption of a convergent Laurent series.
    """
    def __init__(self, line, order=10, fraction=.65):
        if (type(order) is not int or not 4 <= order <= 16 or
                not .4 <= fraction <= .85 or line.beta*line.width < 42):
            raise ValueError("Invalid thermal window or inverse-frequency fit")
        self.line = line
        self.active = np.flatnonzero(abs(line.z.real) >= fraction*line.width)
        if len(self.active) < 2*order:
            raise ValueError("Window too small")
        self.x = line.width/line.z[self.active]
        self.powers = np.arange(1, order+1)
        a = self.x[:, None]**self.powers
        self.ops = {n: np.linalg.pinv(a[:, n:], rcond=1.e-13).T for n in (1, 2)}
        # Integral, left half only. The k=1 logarithm has a real divergence.
        z = line.z[0]
        self.tail = np.zeros(order, complex)
        self.tail[0] = 1j*(np.angle(z)-np.pi)*line.width
        self.tail[1:] = -(line.width/z)**self.powers[:-1]*(line.width/self.powers[:-1])
        y, w = np.polynomial.legendre.leggauss(48)
        s = (y+1)/2
        self.t = np.r_[-line.width/s, line.width/s]+1j*line.height
        self.wt = np.tile(w*line.width/(2*s**2), 2)
        self.basis = (line.width/self.t)**self.powers[:, None]

    def coefficients(self, fields, first, second=None):
        """Leading coefficients are a real mass and, optionally, a complex first moment."""
        m = self.line.width
        a = np.asarray(first, float)/m
        r = np.asarray(fields, complex)[..., self.active]-a[..., None]*self.x
        known = [a]
        if second is not None:
            b = np.asarray(second, complex)/m**2
            known.append(b)
            r -= b[..., None]*self.x**2
        return np.concatenate((np.stack(known, axis=-1), r@self.ops[len(known)]), axis=-1)

    def traces(self, fields, first, second=None):
        """Return thermal traces, including the negative-energy tail, and corrections."""
        a = self.coefficients(fields, first, second)
        raw = -np.trapezoid((fields*self.line.fermi).imag, dx=self.line.step, axis=-1)/np.pi
        part = -(a@self.tail).imag/np.pi
        return raw+part, part

    def matsubara(self, fields, first, count, second=None):
        """Higher-axis values by the Poisson semigroup with numerical tail completion."""
        y = (np.arange(count)+.5)*(2*np.pi/self.line.beta)
        a = self.coefficients(fields, first, second)
        tail = (a@self.basis).imag*self.wt
        z = self.line.z
        out = []
        for u in y:
            val = np.trapezoid(fields.imag/(1j*u-z), dx=self.line.step, axis=-1)
            out.append(-(val+tail@(1/(1j*u-self.t)))/np.pi)
        return np.stack(out, axis=-1)


def fields_from_row(row):
    """Convert the equal-time fields of a recorded solution, without its dynamic function."""
    n, pair = float(row["nf"]), float(row["pair"])
    return np.array([8*n-4, float(row["mu_c"]), float(row["mt"]), moment(n, pair, 1.)])


@dataclass
class Answer:
    x: np.ndarray
    eq: Dynamic
    s: np.ndarray
    g: np.ndarray
    gc: np.ndarray
    g0: np.ndarray
    s2: np.ndarray
    residual: np.ndarray
    diag: dict

    def record(self):
        eq = self.eq
        values = (self.s, self.g, self.gc, self.g0, self.s2)
        return dict(vf=self.x[0], mu=eq.mu, mu_f=eq.mf, mu_c=eq.mc, mt=eq.mt, nf=eq.n,
                    pair=eq.pair, margin=eq.pair-pair_min(eq.n), moment=eq.mass, scaled=self.x[3],
                    charge_error=abs(self.residual[0]+self.residual[1]),
                    nf_error=abs(self.residual[0]/8),
                    n0_error=abs((self.residual[2]-self.residual[0])/8),
                    pair_error=abs(self.residual[3]/42),
                    excess=max(v.imag.max() for v in values), **self.diag)


class Equilibrium:
    """Solve four static equations outside a retarded inner iteration."""
    def __init__(self, line, lattice, model, gamma=1., order=10, fraction=.65, edge=12):
        self.line, self.lattice, self.model = line, lattice, model
        self.gamma = gamma
        self.edge = edge
        self.window = Edges(line, order, fraction)

    def dynamic(self, nu, x):
        vf, mc, mt, c = x
        n = .5+vf/8
        vc = nu-vf
        mu = mc+self.model.w*vf+self.model.v*vc
        mf = mu-self.model.w*vc
        pair = n*n+(c-7*n*(1-n))/42
        return Dynamic(self.line, self.lattice, self.model, mu=mu, mu_f=mf, mu_c=mc,
                       mt=mt, n=n, pair=pair, gamma=self.gamma, edge=self.edge)

    @staticmethod
    def traces(window, eq, g, gc, g0, s):
        return window.traces(np.stack([g, gc, g0, s*g]), [1., 1., 1., 0.],
                             [-eq.shift, -eq.mc-1j*eq.gamma, -eq.mt, eq.mass])

    def evaluate(self, nu, x, initial=None, **controls):
        eq = self.dynamic(nu, x)
        s, (g, gc, g0, s2), rows = eq.solve(initial=initial, **controls)
        (nf, nc, n0, sg), corrections = self.traces(self.window, eq, g, gc, g0, s)
        vf, _, _, c = x
        r = np.array([8*nf-4-vf, 16*nc-8-(nu-vf), 8*n0-4-vf,
                      7*eq.n*(1-eq.n)+6*sg/self.model.u-c])
        if not np.isfinite(r).all():
            raise ArithmeticError("Non-finite equilibrium residual")
        diag = dict(iterations=len(rows), max_overflow=max(it["overflow"] for it in rows),
                    n0_window=n0-rows[-1]["n0"], charge_tail=corrections@[8., 16., 0., 0.],
                    sg_tail=corrections[3], **rows[-1])
        return Answer(np.array(x), eq, s, g, gc, g0, s2, r, diag)

    def solve(self, nu, start, initial=None, *, jac=None, static_tol=1.e-10, tol=2.e-9,
              outer=20, **controls):
        """Damped Broyden with finite differences on demand. Return only a tested root."""
        if not (tol > 0 and static_tol > 0 and outer >= 1):
            raise ValueError("Invalid root controls")
        log = []

        def probe(x, seed, kind):
            v = self.evaluate(nu, np.array(x), initial=seed, tol=tol, **controls)
            log.append(dict(kind=kind, max_error=abs(v.residual).max(), **v.record()))
            if v.diag["ds"] > tol:
                raise ArithmeticError(f'Dynamic residual {v.diag["ds"]:.6g} meV exceeds tolerance')
            return v

        current = probe(start, initial, "start")
        scale = np.array([.02, 1., .2, .025])
        for it in range(outer+1):
            x, y = current.x, current.residual
            if abs(y).max() <= static_tol:
                return current, log, jac
            if it == outer:
                break
            fresh = jac is None
            if fresh:
                delta = scale*1.e-3
                jac = np.column_stack([(probe(x+dx, current.s, "column").residual-y)/1.e-3
                                       for dx in np.diag(delta)])
            d = np.linalg.solve(jac, -y)
            d = d*min(1., 6/max(abs(d).max(), 1.e-30))
            for back in range(8):
                step = d*.5**back
                try:
                    nxt = probe(x+scale*step, current.s, "step")
                except (ArithmeticError, ValueError):
                    continue
                if np.linalg.norm(nxt.residual) < np.linalg.norm(y):
                    jac = jac+np.outer(nxt.residual-y-jac@step, step)/(step@step)
                    current = nxt
                    break
                log[-1]["kind"] = "rejected"
            else:
                if fresh:
                    raise ArithmeticError(f"Backtracking failed, residual {y}")
                jac = None
        raise ArithmeticError(f"Outer solve failed, residual {current.residual}")
