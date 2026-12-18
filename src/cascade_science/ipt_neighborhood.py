"""Global exclusion for a neighborhood of an arbitrary causal hybridization.

The reference measure is a finite rational witness. The admitted measures
need only agree on finitely many Matsubara samples and obey a total mass cap.
"""
from dataclasses import dataclass
from fractions import Fraction as Q

from .ipt_box import C, I, ONE, SCALE, ZERO, symmetric
from .ipt_exclusion import Slab, atom_union, inverse, mass_range, overlap, square
from .thermal_polynomial import PI, ThermalGrid, sqrt_bound


@dataclass(frozen=True)
class Family:
    beta: I
    u: I
    mu: I
    shift: I
    norm: int
    delta: tuple[C, ...]


def rational_center(beta, lines, size):
    """Positive weights are squared matrix elements. No square roots are required."""
    if beta.a <= 0 or size <= 0 or not lines or any(w <= 0 for e, w in lines):
        raise ValueError("Invalid reference measure")
    values = []
    pairs = [(I.of(-e), I.of(w)) for e, w in lines]
    for j in range(size):
        x = (2*j+1)*PI/beta
        real, imag = ZERO, ZERO
        for e, w in pairs:
            a = w/(square(e)+square(x))
            real += a*e
            imag -= a*x
        values.append(C(real, imag))
    return tuple(values)


def family(case, size=512, radius=Q(1, 100000), mu_radius=Q(1, 1000)):
    """Coordinate rectangles for the complex frequency data."""
    beta = I.of(case["beta"])
    centers = [(Q(e), Q(w)) for e, w in case["lines"]]
    norm = case["norm"]
    if (type(norm) is not int or norm <= 0 or sum(w for _, w in centers) > norm**2
            or not 0 <= radius or not 0 <= mu_radius or Q(case["u"]) <= 0):
        raise ValueError("Invalid input family or empty mass constraint")
    delta = rational_center(beta, centers, size)
    err = symmetric(I.of(radius))
    f = Family(beta, I.of(case["u"]), I.of(case["mu"])+symmetric(I.of(mu_radius)),
               I.of(*case["shift"]), norm, tuple(d+C(err, err) for d in delta))
    return f, delta


def domain(d, grid, lo=Q(53, 100), hi=Q(84, 100), mlo=-3, mhi=4):
    """At any F2 root (including nonphysical ones) F1 changes sign on this bracket."""
    if not Q(1, 2) <= lo < hi < 1 or not mlo < mhi:
        raise ValueError("Invalid domain")
    cap = I.of(d.norm)/2+7*d.u/24+d.beta.inv()
    small, large = I.of(lo), I.of(hi)
    left = (d.mu-7*d.u*(small-ONE/2))*(1-small)-cap
    right = (7*d.u*(large-ONE/2)-d.mu)*large-cap
    below = small-grid.at(mlo*grid.den)[0]
    above = grid.at(mhi*grid.den)[0]-large
    if min(v.a for v in (left, right, below, above)) <= 0:
        raise ArithmeticError("Insufficient domain for global exclusion")
    return dict(n=I.of(lo, hi), mt=I.of(mlo, mhi), left=left, right=right, below=below, above=above)


def static(d, count, pieces):
    if not 0 < count <= len(d.delta):
        raise ValueError("Invalid cutoff")
    rows, tail2 = [], d.beta/4
    for j, delta in enumerate(d.delta[:count]):
        w = (2*j+1)*PI/d.beta
        z = C(ZERO, w)
        rows.append((w, atom_union(d, z, pieces)-z, z-delta))
        tail2 -= 2*ONE/(d.beta*w*w)
    if tail2.a <= 0:
        raise ArithmeticError("Infinite tail not resolved")
    tail3 = square(d.beta)/(16*PI*PI*PI*square(I.of(Q(count)-Q(1, 2))))
    return rows, tail2, tail3


def unit_green(w, kernel, variance, other):
    """B = K / (n(1-n) + K*(A-s-z-m)), with a universal resolvent disk."""
    extent = w.inv()
    re, im = symmetric(extent/2), I(-extent.b, 0)
    denom = variance+kernel*other
    if (denom.re.a <= 0 <= denom.re.b and denom.im.a <= 0 <= denom.im.b):
        return C(re, im)
    raw = kernel*inverse(denom)
    return C(overlap(re, raw.re), overlap(im, raw.im))


class ThermalSlab(Slab):
    """The charge and mass tests use no finite-bath assumption."""

    def __init__(self, d, mt, n, kernels, base, sharpen=False):
        self.sharpen = sharpen
        self.n, self.u = n, d.u
        self.factor = 2*d.beta.inv()
        a, b = n.fractions()
        self.q = I.of(b*(1-b), a*(1-a))
        self.h = d.mu-7*d.u*(self.n-ONE/2)
        self.variance = I.of(0, d.norm**2)
        points, self.tail2, self.tail3 = base
        self.rows = []
        for (w, atom, start), k in zip(points, kernels, strict=True):
            unit = unit_green(w, k, self.q, atom-mt)
            sx = square(d.u)*unit
            level = start+self.h
            self.rows.append((level.re, level.im, sx.re, sx.im))
        self.last_mass = max(0, (-w*unit.im).a)
        self.omitted = w+2*PI/d.beta

    def mass(self, x):
        plain = super().mass(x)
        if not self.sharpen or not x.b:
            return plain
        # q_F=-omega Im F is nondecreasing. For a normalized measure,
        # |omega Re F|² <= q_F(1-q_F), and q_G >= 1-M2(G)/omega².
        second = square(self.h)+self.variance+x*square(self.u)
        a = max(0, (1-second/square(self.omitted)).a)
        b = self.last_mass
        c, d = (I(max(t, SCALE//2), max(t, SCALE//2)) for t in (a, b))
        cross = sqrt_bound(c*(1-c)*d*(1-d))
        upper = cross-I(a, a)*I(b, b)
        # The plain upper bound included the positive tail coefficient +1.
        # Subtract a lower bound on the gap to the improved upper coefficient.
        improvement = (1-upper)*self.tail2*x*square(self.u)*6/self.u
        return I(plain.a, plain.b-max(0, improvement.a))


def validate(domain, results, pair_relax=Q(0)):
    """Confirm that the signed exclusions form a full cover without gaps."""
    edge = domain["mt"].a
    for row in results:
        m, n = row["mt"], row["n"]
        if m.a != edge or m.b <= m.a:
            raise ArithmeticError("Gap in auxiliary potential")
        edge = m.b
        if row["reason"] == "outside":
            if not (n.b < domain["n"].a or n.a > domain["n"].b):
                raise ArithmeticError("Overlapping occupation interval")
            continue
        if row["reason"] == "undecided":
            continue
        span = mass_range(n, pair_relax)
        cursor = span.a
        for a, b, method, v in row["cells"]:
            if a != cursor or b < a or not (
                    (method == "charge" and (v.b < 0 or v.a > 0)) or
                    (method == "mass_upper" and v.b < 0) or (method == "mass_lower" and v.a > 0)):
                raise ArithmeticError("Invalid exclusion")
            cursor = b
        if cursor != span.b:
            raise ArithmeticError("Incomplete coverage of physical masses")
    if edge != domain["mt"].b:
        raise ArithmeticError("Incomplete coverage of auxiliary potentials")
    return all(r["reason"] != "undecided" for r in results)


def exclusion(d, count=64, depth=6, mass_depth=5, pieces=64, denominator=8,
              pair_relax=Q(0), sharpen=False):
    """Cover each interpolation cell, including all allowed causal completions."""
    if (not 0 <= depth <= 14 or not 0 <= mass_depth <= 10 or not 1 <= pieces <= 2048 or pair_relax < 0
            or type(denominator) is not int or not 1 <= denominator <= 64 or SCALE % denominator):
        raise ValueError("Invalid resolution")
    grid = ThermalGrid(d.beta, I.of(d.norm**2), d.delta, count, denominator)
    region = domain(d, grid)
    base = static(d, count, pieces)
    rows = []
    scale = SCALE//denominator
    for j in range(region["mt"].a//scale, region["mt"].b//scale):
        stack = [(I(j*scale, (j+1)*scale), 0)]
        while stack:
            mt, k = stack.pop()
            n, kernels = grid.thermal(j, mt)
            cells, reason = [], ""
            if n.b < region["n"].a or n.a > region["n"].b:
                reason = "outside"
            else:
                n = overlap(n, region["n"])
                slab = ThermalSlab(d, mt, n, kernels, base, sharpen)
                cells = slab.exclude(mass_depth, pair_relax)
                if cells:
                    reason = "covered"
            if not reason and k < depth:
                mid = (mt.a+mt.b)//2
                stack.extend([(I(mid, mt.b), k+1), (I(mt.a, mid), k+1)])
            else:
                rows.append(dict(mt=mt, n=n, reason=reason or "undecided", depth=k, cells=cells))
    ok = validate(region, rows, pair_relax)
    errors = {j: value[2] for j, value in grid.nodes.items()}
    return region, rows, ok, errors
