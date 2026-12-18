"""First-order enclosures on a real unit box with a rigorous complex disk remainder.

Integers are scaled by 2**112. All input intervals are rounded outwards. The
real and imaginary linear coefficients track the same real variables.
"""
from fractions import Fraction as Q
from math import isqrt

from .ipt_box import C, I, SCALE

BITS = 112
U = 1 << BITS
RATIO = SCALE//U


def up(num, den=U):
    return -(-num//den)


def length(a, b):
    return isqrt(a*a+b*b)+1 if a or b else 0


def _parts(i):
    mid = (i.a+i.b+RATIO)//(2*RATIO)
    return mid, up(max(mid*RATIO-i.a, i.b-mid*RATIO), RATIO)


def disc(z):
    if isinstance(z, I):
        x, e = _parts(z)
        return x, 0, e
    if isinstance(z, C):
        x, p = _parts(z.re)
        y, q = _parts(z.im)
        return x, y, length(p, q)
    if type(z) is int:
        return U*z, 0, 0
    if type(z) is Q or type(z) is str:
        return disc(I.of(z))
    raise TypeError("Use integers or exact interval inputs")


def scalar(x):
    return x if isinstance(x, A) else A(*disc(x))


class A:
    __slots__ = ("x", "y", "err", "d", "span")

    def __init__(self, x=0, y=0, err=0, d=()):
        if err < 0:
            raise ArithmeticError("Negative radius")
        self.x, self.y, self.err, self.d = x, y, err, d
        if d:
            rx = sum(abs(p) for p, q in d)
            ry = sum(abs(q) for p, q in d)
            self.span = length(rx, ry)+err
        else:
            self.span = err

    @classmethod
    def var(cls, radii, j, value=0, imaginary=False):
        x, y, e = disc(value)
        v = radii[j]
        vec = [(0, 0)]*len(radii)
        vec[j] = (0, v) if imaginary else (v, 0)
        return cls(x, y, e, tuple(vec))

    @classmethod
    def linear(cls, center, slopes, radii):
        x, y, rem = disc(center)
        vec = []
        for c, size in zip(slopes, radii, strict=True):
            a, b, er = disc(c)
            vec.append(((a*size) >> BITS, (b*size) >> BITS))
            rem += up(er*size)+2
        return cls(x, y, rem, tuple(vec))

    def norm(self):
        return length(self.x, self.y)+self.span

    def real_interval(self):
        r = self.err+sum(abs(a) for a, b in self.d)
        return I((self.x-r)*RATIO, (self.x+r)*RATIO)

    def real(self):
        return A(self.x, 0, self.err, tuple((a, 0) for a, b in self.d))

    def imag(self):
        return A(self.y, 0, self.err, tuple((b, 0) for a, b in self.d))

    def widen(self, err):
        if err < 0:
            raise ValueError("Negative error")
        return A(self.x, self.y, self.err+err, self.d)

    def __neg__(self):
        return A(-self.x, -self.y, self.err, tuple((-a, -b) for a, b in self.d))

    def __add__(self, other):
        t = scalar(other)
        vec = (tuple((a+c, b+d) for (a, b), (c, d) in zip(self.d, t.d, strict=True))
               if self.d and t.d else self.d or t.d)
        return A(self.x+t.x, self.y+t.y, self.err+t.err, vec)

    __radd__ = __add__

    def __sub__(self, t):
        return self+(-scalar(t))

    def __rsub__(self, t):
        return -self+t

    def __mul__(self, other):
        t = scalar(other)
        a, b, c, d = self.x, self.y, t.x, t.y
        if self.d and t.d:
            vec = tuple(((c*p-d*q+a*r-b*s) >> BITS, (c*q+d*p+a*s+b*r) >> BITS)
                        for (p, q), (r, s) in zip(self.d, t.d, strict=True))
        elif self.d:
            vec = tuple(((c*p-d*q) >> BITS, (c*q+d*p) >> BITS) for p, q in self.d)
        else:
            vec = tuple(((a*r-b*s) >> BITS, (a*s+b*r) >> BITS) for r, s in t.d)
        err = up(length(a, b)*t.err+length(c, d)*self.err+self.span*t.span)
        # Each exact complex product/derivative is floored once per component.
        return A((a*c-b*d) >> BITS, (a*d+b*c) >> BITS, err+2*(len(vec)+1), vec)

    __rmul__ = __mul__

    def inv(self):
        x, y = self.x, self.y
        den = x*x+y*y
        k = isqrt(den)
        if k <= self.span:
            raise ArithmeticError("Reciprocal not resolved on the entire box")
        a, b = (y*y-x*x)*U**2, (2*x*y)*U**2
        m = den**2
        vec = tuple(((a*p-b*q)//m, (a*q+b*p)//m) for p, q in self.d)
        # (c+h)^-1 = c^-1 - h/c² + h²/(c²(c+h)).
        err = up(U**2*((k-self.span)*self.err+self.span**2), den*(k-self.span))
        return A((x*U**2)//den, (-y*U**2)//den, err+2*(len(vec)+1), vec)

    def __truediv__(self, t):
        return self*scalar(t).inv()
