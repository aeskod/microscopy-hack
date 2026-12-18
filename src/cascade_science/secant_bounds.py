"""Rigorous chord bounds for local uniqueness and an equilibrium integrability test."""
from dataclasses import dataclass

from .affine_disks import A, U, up
from .atomic_jets import bounds
from .coupled_bounds import (DENSITY_V, W, ambient_high, atomic_correction, auxiliary,
                             kernel_coefficients, params, positive, radius, responses)
from .ipt_box import I, ONE, SCALE, ZERO
from .ipt_exclusion import square
from .thermal_polynomial import sqrt_bound
from .thermal_secants import bath_response, variation


def enclose(value):
    """Forget finite box variables, preserving the full complex disk."""
    return A(value.x, value.y, value.span)


def size(form):
    return positive(form.norm())


class FourierError:
    """Support function bounds on the same Fourier remainder across all rows."""

    def __init__(self, v):
        self.sup = positive(v.kernel_error)
        self.norm = v.kernel_norm
        self.sum = self.square_sum = ZERO

    def add(self, weight):
        self.sum += weight
        self.square_sum += square(weight)

    def radius(self, scale):
        return min(radius(self.sum*scale*self.sup), radius(sqrt_bound(self.square_sum*scale)*self.norm))


@dataclass(frozen=True)
class Point:
    b: A
    ds: A
    dk: A
    dt: A
    s: A
    green: A
    rho: I


class Chords:
    """Enclosures on the line between any two zeros in a degree box, t=1."""

    def __init__(self, grid, box, passes=3):
        self.g = g = grid
        self.box = box
        self.k = k = (len(box)-4)//2
        if (k < 1 or len(box) != 4+2*k or g.damping != ZERO or not 1 <= passes <= 12 or
                not all(type(v) is int and v > 0 for v in box)):
            raise ValueError("Requires a valid zero-damping cylinder")
        n, m, x, mc, shift, mf, h, strength = params(g, box)
        self.n, self.x = n.real_interval(), x.real_interval()
        self.atomic, self.aq, self.au = bounds(g.beta, (mf+shift).real_interval(), g.interaction)
        tm = mf-9*g.interaction/4-m
        if (size(tm)+self.atomic).b > 50*SCALE:
            raise ArithmeticError("Atomic denominator tail estimate invalid")
        self.coeffs = kernel_coefficients(g, k)
        self.fc = [bath_response(g, k, i) for i in (1, 2)]
        high = ambient_high(g, k, mc, h)
        corrections = atomic_correction(g, mf, shift)
        for _ in range(passes-1):
            _, _, high, _ = responses(g, box, self.coeffs, corrections, high)
        # Each endpoint obeys these bounds. Disks, coordinate rectangles
        # and the set of positive measures are convex along the whole chord.
        self.high = high
        n0, ek = auxiliary(g, box, high, m)
        self.n0 = n0.real_interval()
        if self.n0.a*100 < 70*SCALE or self.n0.b*100 > 72*SCALE:
            raise ArithmeticError("Thermal moment not enclosed")
        q0 = n0*(1-n0)
        self.points = []
        for j, z in enumerate(g.z):
            (f0, c0), _ = g.rows[j]
            kernel = A.linear(g.thermal["value"][j], self.coeffs[j], box).widen(ek)
            den = (q0+kernel*(tm+corrections[j])).inv()
            b = kernel*den
            sig = b*strength
            f = h+z-sig
            rho = max(up((f-f0).norm()*SCALE, f0.im.a), up((mc+z-c0).norm()*SCALE, c0.im.a))
            if rho >= U:
                raise ArithmeticError("Lattice differential not enclosed")
            if j < k:
                pert = A.var(box, 4+2*j)+A.var(box, 5+2*j, imaginary=True)
            else:
                pert = A(err=high[j-k])
            green = (f-pert-g.thermal["delta"][j]).inv()
            coeff = strength*den*den
            # dS=B d(strength) + strength*den²*(q0 dK-K dq0-K² dT).
            self.points.append(Point(enclose(b), enclose(-coeff*kernel), enclose(coeff*q0),
                                     enclose(-coeff*kernel*kernel), enclose(sig),
                                     enclose(green), positive(rho)))

    def thermal_tails(self, v, H, dc, dh, dt, dmass):
        """Trace derivative errors and the weighted sup of the high bath response."""
        g, a = self.g, self.g.omega
        t = g.tail
        factor = 1100*ONE/square(1-50*ONE/a)
        first, second = v.first+size(dt), v.second
        ds_max = size(dmass)/a+factor*(first+sqrt_bound(g.beta)*second)/square(a)
        # |G²-z^-2| <= 24/w³, |g_c' + dc/z²| via the full resolvent.
        ds_sum = size(dmass)*t[3]+factor*(first*t[4]+second*sqrt_bound(t[6])/a)
        f_error = 24*size(dh)*t[3]+ds_sum+H*t[4]
        c_error = 400*size(dc)*t[3]+79**2*(size(dh)+ds_max)*t[4]
        # The real part of a real multiple of 1/z³ vanishes. Replacing
        # G by 1/z costs 12/w², and (1+TP)^-2 by 1 costs <=101/(w(1-50/W)^2).
        sg_error = (35000*size(dmass)*t[4]+factor*(113*v.first*t[4]+size(dt)*t[3]+second*sqrt_bound(t[6]))
                    +1100*((size(dh)+ds_max)*t[3]+H*t[5]))
        maximum = 729*(size(dc)+square(79*ONE/a)*(size(dh)+ds_max))
        return f_error, c_error, sg_error, maximum

    def high_residual(self, radii, dh, dc, dmass, dt, raw):
        """Remove the linear part D_f*dh+D_c*dc from the high bath directions."""
        residual = []
        dq = raw.occupancy*(1-2*self.n0)
        for j in range(self.k, self.g.size):
            (f0, c0), _ = self.g.rows[j]
            d, df, *_ = self.g.lat[j]
            point = self.points[j]
            dk = A.linear(0, self.coeffs[j]+[0, 0], radii).widen(raw.kernel_error)
            ds = dmass*point.b+dq*point.ds+dk*point.dk+dt*point.dt
            rho = point.rho
            scaled = max((size(dh-ds)/f0.im).b, (size(dc)/c0.im).b)
            err = I(0, scaled)*rho*(2-rho)/square(1-rho)
            # The chord's bath direction is the *mean* lattice derivative
            # along it. Retain only terms independent of the interpolation point.
            width = err*(-d.im)+(size(ds)+positive(dh.err))*I(0, df.re.radius()+df.im.radius())
            residual.append(radius(width))
        return residual

    def system(self, radii, high_direction):
        """One normalized differential, including independent dnu and dU columns."""
        g, k, u = self.g, self.k, self.g.interaction
        if len(radii) != len(self.box)+2 or any(type(t) is not int or t < 0 for t in radii):
            raise ValueError("Invalid finite direction sizes")
        dn, dm, dx, dc, dnu, du = (A.var(radii, j) for j in (0, 1, 2, 3, -2, -1))
        dmu = dc+dn*(8*(W-DENSITY_V))+dnu*DENSITY_V
        dmf = dmu-(dnu-8*dn)*W
        dh = dmf-7*dn*u-7*du*(self.n-ONE/2)
        dt = (dmf-du*(9*ONE/4)-dm).widen(radius(self.aq*size(dmu)+self.au*size(du)))
        dmass = dx*square(u)+2*du*(self.x*u)
        raw = variation(g, self.box, self.high, radii, high_direction)
        residual = self.high_residual(radii, dh, dc, dmass, dt, raw)
        v = variation(g, self.box, self.high, radii, high_direction, residual)
        fixed = A(d=dh.d)
        dn0 = v.occupancy+fixed*self.fc[0][0]+dc*self.fc[1][0]
        dq = dn0*(1-2*self.n0)
        H = positive(high_direction)
        ef, ec, es, maximum = self.thermal_tails(raw, H, dc, dh, dt, dmass)
        occ, trace, charge = A(), A(), A()
        fit, product, lat = (FourierError(v) for _ in range(3))
        image = []
        worst = g.size
        for j, point in enumerate(self.points):
            w = g.z[j].im
            (f0, c0), _ = g.rows[j]
            d, df, cross, gc, cf, cc = g.lat[j]
            dk = A.linear(0, self.coeffs[j]+[0, 0], radii)
            dk += fixed*self.fc[0][1][j]+dc*self.fc[1][1][j]
            ds = dmass*point.b+dq*point.ds+dk*point.dk+dt*point.dt
            # Separate the Fourier error from ds for the three summed
            # functionals. Pointwise tests still need its full radius.
            partial = dh-ds
            dfarg = partial.widen(up(point.dk.norm()*v.kernel_error))
            if j < k:
                pert = A.var(radii, 4+2*j)+A.var(radii, 5+2*j, imaginary=True)
            else:
                high_bound = 729*(size(dc)+square(79*ONE/w)*size(dfarg))
                if high_bound.b > maximum.b:
                    maximum, worst = high_bound, j
                pert = (fixed*df+dc*cross).widen(residual[j-k])
            # Differentiate the resolvent series inside its convergence disk.
            rho = point.rho
            scaled = max((size(dfarg)/f0.im).b, (size(dc)/c0.im).b)
            err = I(0, scaled)*rho*(2-rho)/square(1-rho)
            c = (partial*cf+dc*cc).widen(radius(err*(-gc.im)))
            if j < k:
                update = (dfarg*df+dc*cross).widen(radius(err*(-d.im)))
                image.extend([update.real(), update.imag()])
            squared = point.green*point.green
            green = -(partial-pert)*squared
            fit.add(size(point.dk*squared))
            product.add(size(point.dk*(point.green+point.s*squared)))
            lat.add(size(point.dk*cf))
            occ += green.real()
            trace += (ds*point.green+green*point.s).real()
            charge += c.real()

        occ = (occ*g.scale+dh*g.tail[2]).widen(radius(ef)+fit.radius(g.scale))
        trace = (trace*g.scale-dmass*g.tail[2]).widen(radius(es)+product.radius(g.scale))
        charge = (charge*g.scale+dc*g.tail[2]).widen(radius(ec)+lat.radius(g.scale))
        # Multiply the mass equation by U before taking the derivative.
        fm = (7*dn*(1-2*self.n)-dx)*u+du*(7*self.n*(1-self.n)-self.x)+6*trace
        equations = [dn0-dn, occ-dn, fm, 8*dn+16*charge-dnu]
        diagnostics = dict(thermal=v.kernel_error, rms=radius(v.kernel_norm), high=radius(maximum), worst=worst,
                           occ_parseval=fit.radius(g.scale), product_parseval=product.radius(g.scale),
                           a1=radius(raw.first), a2=radius(raw.second),
                           first_residual=residual[0], n0=dn0.err, raw_n0=raw.occupancy.err,
                           tail_f=radius(ef), tail_c=radius(ec), tail_sg=radius(es))
        return equations, image, diagnostics
