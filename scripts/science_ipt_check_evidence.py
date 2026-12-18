"""Offline proof checker for the SU(8) frequency disks. Python standard library only.

No code, bound, FFT, or rounded sum from either simulator or the original
interval proof is imported. Input consists of a bounded JSON header followed
by 512 little-endian quadruples (Re G, Im G, Re S, Im S) in each record.
"""
import argparse
from collections import Counter
from decimal import Context, Decimal as D, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction as Q
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from math import comb, isqrt, prod
from pathlib import Path
import re
import struct


LOW = Context(prec=55, rounding=ROUND_FLOOR)
HIGH = Context(prec=55, rounding=ROUND_CEILING)
N, G, S = 512, 2**50, 2**30
BLOCK = N*32
MARKS = (1023, 511, 255, 127, 63, 31)
METHODS = ("facet", "first", "second", "chain", "current")
MATERIAL = ("theta", "gamma", "prime", "lam", "u")
# Canonical tuples from the input NPZ headers and the independent trajectory census.
PUBLIC_KEYS = "c74cb2cd91e7352e95a12c2bcc20e7698f5aed7f8ea347b0414793a995666746"
TRAJECTORIES = "b54d9f3a37913df5eca92f27a417e354e41d3dd73cb02df7d25b987fa43ee07c"
CENTERS = "3ad43f46eb74780c6bfee860d7f13e517d6140377a3b3edbf35cedbe358191e9"
ZERO, ONE = D(0), D(1)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def decimal(q, context):
    if isinstance(q, D):
        return q
    v = Q(q)
    return context.divide(D(v.numerator), D(v.denominator))


class Band:
    """Directed decimal interval operations, with no implicit mixed-precision arithmetic."""
    __slots__ = ("l", "h")

    def __init__(self, lo, hi=None):
        self.l = decimal(lo, LOW)
        self.h = decimal(lo if hi is None else hi, HIGH)
        require(self.l.is_finite() and self.h.is_finite() and self.l <= self.h, "Empty or invalid interval")

    def __neg__(self):
        return Band(self.h.copy_negate(), self.l.copy_negate())

    def __add__(self, y):
        y = band(y)
        return Band(LOW.add(self.l, y.l), HIGH.add(self.h, y.h))

    __radd__ = __add__

    def __sub__(self, y):
        return self+(-band(y))

    def __rsub__(self, y):
        return (-self)+y

    def __mul__(self, y):
        y = band(y)
        pairs = ((self.l, y.l), (self.l, y.h), (self.h, y.l), (self.h, y.h))
        return Band(min(LOW.multiply(a, b) for a, b in pairs),
                    max(HIGH.multiply(a, b) for a, b in pairs))

    __rmul__ = __mul__

    def __truediv__(self, y):
        y = band(y)
        require(y.h < 0 or y.l > 0, "Unresolved denominator")
        return self*Band(LOW.divide(ONE, y.h), HIGH.divide(ONE, y.l))

    def squared(self):
        top = max(self.l.copy_abs(), self.h.copy_abs())
        bottom = ZERO if self.l <= ZERO <= self.h else min(self.l.copy_abs(), self.h.copy_abs())
        return Band(LOW.multiply(bottom, bottom), HIGH.multiply(top, top))

    def meet(self, *args):
        return Band(max(x.l for x in (self, *args)), min(x.h for x in (self, *args)))


def band(x):
    return x if isinstance(x, Band) else Band(x)


def noise(radius):
    value = band(radius).h
    require(value >= 0, "Negative uncertainty")
    return Band(value.copy_negate(), value)


def root_upper(r):
    x = Q(band(r).h)*10**72
    require(x >= 0, "Negative norm")
    return Band(0, Q(isqrt(x.numerator//x.denominator)+1, 10**36))


def arctan_inv(k):
    # Alternating Taylor series. Return rational endpoints.
    part = sum(Q((-1)**i, (2*i+1)*k**(2*i+1)) for i in range(50))
    return Band(part, part+Q(1, 101*k**101))


PI = 16*arctan_inv(5)-4*arctan_inv(239)
HALF = Band("0.5")
BETA = Q(4505353749043757, 4503599627370496)
B = Band(BETA)
RATE = Band(2)/B
OMEGA = PI/B
W = tuple(OMEGA*j for j in MARKS)
WW = tuple(x.squared() for x in W)
EG = Q(1, 10**8)+Q(1, G)
ES = Q(1, 10**4)+Q(1, S)


def powers():
    sums = []
    for k, total in zip((2, 4, 6), (B/4, B*B*B/48, B*B*B*B*B/480), strict=True):
        finite = sum(Q(1, (2*i+1)**k) for i in range(N))
        tail = total-RATE*Band(finite)/prod([OMEGA]*k)
        require(tail.l > 0, "Thermal tail")
        sums.append(tail)
    return (*sums, sums[0]/(OMEGA*(2*N+1)))


T2, T4, T6, T3 = powers()


@lru_cache(maxsize=64)
def capacity(theta, gamma, prime, lam):
    """Separate upper bound by a finer partition of the radial coordinate."""
    theta, gamma, prime, lam = map(Q, (theta, gamma, prime, lam))
    require(0 < theta < 2 and lam >= 0, "Unknown material")
    v = (prime*Q(1703, 1000)*theta*Q(PI.h)/180)**2
    a = (lam*4*Q(PI.l)/3)**2
    bins = 256
    cost = Q()
    for j in range(bins):
        x = a*j/bins
        denominator = Q(1)
        for k in range(7, 0, -1):
            denominator = 1+denominator*x/k
        cost = max(cost, (gamma**2+v*(j+1)/bins)/denominator)
    return cost


def unpack(buf, u):
    """Sum exact Gaussian integers. Enclose all simultaneous perturbations, even cubic ones."""
    fields = [0]*5
    widths = [0]*6
    points = {}
    err = [EG, ES, EG*ES, ES*ES, EG*ES*ES]
    a, b, d, f, h = err
    for r, (x, y, c, t) in enumerate(struct.iter_unpack("<4q", buf)):
        k = 2*r+1
        # Complex centers have absolute error at most one dyadic unit from rounding.
        p, q = c*x-t*y, t*x+c*y
        m = (c*c-t*t)*x-2*c*t*y+c*(G*S)
        fields[0] += x
        fields[1] += p
        fields[2] += m
        fields[3] -= k*y
        fields[4] -= k*q
        a1, a2 = abs(x)+abs(y), abs(c)+abs(t)
        a3, a4 = c*c+t*t, abs(G*S+2*p)+2*abs(q)
        widths[0] += a1
        widths[1] += a2
        widths[2] += k*a1
        widths[3] += k*a2
        widths[4] += a3
        widths[5] += a4
        if k in MARKS:
            im = (c*c-t*t)*y+2*c*t*x+t*(G*S)
            delta = Q(a4, G*S)*b+Q(a3, S*S)*a+Q(a1, G)*f+2*Q(a2, S)*d+h
            points[k] = (
                (Band(Q(x, G))+noise(a), Band(Q(y, G))+noise(a)),
                ((Band(Q(c, S))+noise(b))/u.squared(), (Band(Q(t, S))+noise(b))/u.squared()),
                ((Band(Q(m, G*S*S))+noise(delta))/u.squared(), (Band(Q(im, G*S*S))+noise(delta))/u.squared()),
            )
    p, q, p1, q1, s2, grad = widths
    errors = [N*a, Q(p, G)*b+Q(q, S)*a+N*d,
              Q(grad, G*S)*b+Q(s2, S*S)*a+Q(p, G)*f+2*Q(q, S)*d+N*h,
              N*N*a, Q(p1, G)*b+Q(q1, S)*a+N*N*d]
    base = [RATE*(Band(Q(x, scale))+noise(e)) for x, scale, e in
            zip(fields, (G, G*S, G*S*S, G, G*S), errors, strict=True)]
    base[2] = base[2]/u.squared()
    base[3] = base[3]*OMEGA-N*RATE
    base[4] = base[4]*OMEGA
    return base, [points[k] for k in MARKS]


@lru_cache(maxsize=64)
def coefficients(indices):
    require(1 <= len(indices) <= 3 and len(set(indices)) == len(indices)
            and all(0 <= k < 6 and type(k) is int for k in indices), "Bad nodes")
    result = []
    for j in indices:
        rest = [k for k in indices if k != j]
        value = prod(Q(MARKS[j]**2, MARKS[j]**2-MARKS[k]**2) for k in rest)
        poly = T2-T4*sum(WW[k] for k in rest)
        if len(rest) == 2:
            poly = poly+T6*prod(WW[k] for k in rest)
        result.append((j, Band(value), poly))
    return result


SUBSETS = tuple(tuple(range(j, j+k)) for k in (1, 2, 3) for j in range(7-k))


def integrated(data, column, subset):
    weight, odd, tail = Band(0), Band(0), Band(0)
    for j, c, multiplier in coefficients(subset):
        re, im = data[j][column]
        w = c*WW[j]*re
        weight -= c*W[j]*im
        odd -= w
        tail += w*multiplier
    return weight, odd, tail


def thermal_tail(values, mass):
    return noise(mass/2).meet(*(k+noise((mass-w)/2) for w, _, k in values))


def charge(raw, data, u):
    by = [[integrated(data, c, i) for i in SUBSETS] for c in range(3)]
    n = (HALF+raw[0]+thermal_tail(by[0], Band(1))).meet(Band(0, 1))
    limit = 7*(HALF.squared()-(n-HALF).squared())
    mass = Band(max(ZERO, *(x[0].l for v in by[1:] for x in v)), limit.h)
    hi = 1+W[0]*data[0][0][1]
    require(hi.h >= 0, "Negative G deficit")
    for _ in range(8):
        hs = mass+W[0]*data[0][1][1]
        require(hs.h >= 0, "Negative S deficit")
        width = 3*(hs+hi*mass)/2
        t = raw[1]/u+u*T2*(Band(0, width.h)-mass)
        t = Band(t.l, min(ZERO, t.h))
        mass = mass.meet(limit+6*t)
    r = raw[2]+thermal_tail(by[2], mass)
    return n, t, mass, r, limit, by[1]


def facet(key, n, t, c, r):
    # Condition on n_a=1 or 0 and use M=Q+n_a.
    require(key in ["P"+str(j) for j in range(1, 8)]+["H"+str(j) for j in range(7)], "Unknown facet")
    z = 7*n-int(key[1])
    if key[0] == "H":
        return -((c/2-r)-(2*z-1)*t+z*(z-1)*(1-n))
    return -((c/2+r)+(2*z+1)*t+z*(z+1)*n)


def band_moment(s, n, c, u, e, cap, k3, sampled, data, required, marker):
    m4 = 7*(1-2*n)*k3+7*s*c
    wp = root_upper((e.squared()+cap)*c+2*e*u*k3+u.squared()*m4)+7*root_upper(cap)
    top = wp.squared()-(u*c).squared()
    allowed = noise(root_upper(top*c))
    for w, first, _ in sampled:
        allowed = allowed.meet(first+noise(root_upper(top*Band(0, (c-w).h))))
    for j, d in enumerate(data):
        allowed = allowed.meet(-WW[j]*d[1][0]+noise(top/(2*W[j])))
    require(marker in ("+", "-"), "First moment sign")
    return allowed-required if marker == "+" else required-allowed


def cauchy(method, indices, data, c, h, u, e, cap, k3, moments, link, required):
    m1, m2, m3 = moments
    t, v = link
    # Upper envelope on integer q=-4..4. It suffices to bound each polynomial separately.
    k4 = []
    for k in range(-4, 4):
        g = (2*k+1)*(m3-16*m1)+k*(k+1)*(16-m2)+16*m2
        k4.append(g.h)
    centered = (Band(min(k4))/2+11*m2/8+Q(1, 16)
                -4*h*k3-6*h.squared()*c-h.squared().squared())
    # Choose the most favorable upper bound for each physically possible term.
    bare = ((e.squared()+cap)*c+2*u*e*k3+u.squared()*(centered-c.squared()))
    mixed = 4*u*(root_upper(cap)*c+h*v-(h.squared()+Q(7, 4))*t)+2*e*v
    flow = 3*(20-m2)*cap-40*t.squared()
    if method == "chain":
        if t.h < 0:
            # Different order of algebra from the first implementation.
            directed = 2*e*v+4*u*(v.squared()/t-h*v-7*t/4)
            mixed = min(mixed, directed, key=lambda x: x.h)
        flow = min(flow, 7*(20-m2)*cap/4, key=lambda x: x.h)
    ceiling = bare+mixed+flow
    weight, odd, _ = integrated(data, 1, indices)
    second = sum(a*WW[j]*(c+W[j]*data[j][1][1]) for j, a, _ in coefficients(indices))
    missing = Band(0, (c-Band(max(ZERO, weight.l))).h)
    unused = Band(0, (ceiling-Band(max(ZERO, second.l))).h)
    return (required-odd).squared()-missing*unused


def projection(marker, data, n, mu, u, cap, c, moments, link):
    alpha, j, vector = json.loads(marker)
    require(type(alpha) is int and 1 <= alpha <= 256 and type(j) is int and 0 <= j < 6
            and len(vector) == 13 and all(type(v) is int and abs(v) < 2**55 for v in vector),
            "Bad trial direction")
    params = [Band(Q(v, 2**20)) for v in vector]
    a = params[:8]
    lam, coupling = params[8:10]
    offset = sum(coef*m for coef, m in zip(params[8:], link+moments, strict=True))
    measured = WW[j]*(c+W[j]*data[j][2][1])
    step = [b-a0 for a0, b in zip(a[:-1], a[1:], strict=True)]
    site, bonds = [], []
    for k in range(8):
        z = Band(k)-Q(7, 2)
        bare = u*z-mu
        norm = 1+(1+alpha)*(cap+bare.squared())/WW[j]
        site.append(2*(k-7*n)*bare*a[k]-norm*a[k].squared())
        multiplier = (k*step[k-1] if k else Band(0))-((7-k)*step[k] if k < 7 else 0)
        weight = (8-k)*(k+1)
        bonds.append(weight*cap*(multiplier-lam-z*coupling).squared()/64)
    penalty = [49*(1+alpha)*cap*v.squared()/(WW[j]*alpha) for v in step]
    diag = []
    for m in range(9):
        q = m-4
        # Explicitly assign the active flavor and one more flavor before counting the other six.
        terms = []
        for active, other in product((0, 1), repeat=2):
            rest = m-active-other
            if 0 <= rest <= 6:
                terms.append(comb(6, rest)*(site[m-active]-penalty[rest]))
        fix = sum(v*q**k for k, v in enumerate(params[10:], 1))
        diag.append(sum(terms)/comb(8, m)+offset-measured-fix)
    # Positive LDL pivots on the pessimistic tridiagonal matrix, from the high-charge end.
    pivots = [Band(diag[-1].l)]
    for k in range(7, -1, -1):
        require(pivots[-1].l > 0, "Nonpositive pivot")
        pivots.append(Band(diag[k].l)-Band(bonds[k].h)/pivots[-1])
    return min(pivots, key=lambda x: x.l)


def test(row, buf):
    require(Q(row["beta"]) == BETA and 0 < Q(row["u"]) <= 150 and len(buf) == BLOCK, "Scale or size")
    require(sha256(buf).hexdigest() == row["prefix"], "Changed frequency centers")
    cap = row["cap"]
    require(type(cap) is int and 0 < cap <= 10000 and
            capacity(*(row[k] for k in ("theta", "gamma", "prime", "lam"))) <= cap, "Bath cap too low")
    u, mu = Band(row["u"]), Band(row["mf"])+noise(Q(1, 100))
    key, marker = row["method"], row["witness"]
    require(key in METHODS, "Unknown bound")
    raw, data = unpack(buf, u)
    n, t, c, r, s, sampled = charge(raw, data, u)
    if key == "facet":
        return facet(marker, n, t, c, r)
    h = 7*(n-HALF)
    e = h*u-mu
    k3 = 5*r+(1-2*n)*(7*s/2+28*t)
    # Recover expectations of the total and charge-weighted impurity-bath links.
    link = 2*(raw[3]-e*raw[0]-raw[1]+noise(cap*T2))
    extra = (raw[4]-e*raw[1])/u-u*raw[2]+noise(cap*u*c*T3)
    weighted = 2*extra+h*link
    required = e*c+u*k3+weighted
    if key == "first":
        return band_moment(s, n, c, u, e, cap, k3, sampled, data, required, marker)
    d = 8*n-4
    moments = [d, 4*(c+h.squared()-Q(1, 4))/3,
               (8*(k3+3*h*c+h.squared()*h)-23*d/4)/5]
    if key == "current":
        return projection(marker, data, n, mu, u, cap, c, moments, [link, weighted])
    indices = tuple(int(z) for z in marker.split(","))
    return cauchy(key, indices, data, c, h, u, e, cap, k3, moments, [link, weighted], required)


def inventory(rows):
    data = json.dumps(sorted(rows), separators=(",", ":")).encode("ascii")
    return sha256(data).hexdigest()


def fields(pairs):
    row = dict(pairs)
    require(len(row) == len(pairs), "Duplicate field")
    return row


class CompressedStream:
    """Hash exactly the bytes passed to the gzip decoder in a single traversal."""

    def __init__(self, stream):
        self.stream = stream
        self.digest = sha256()

    def read(self, size):
        data = self.stream.read(size)
        self.digest.update(data)
        return data


def records(path, expected=None):
    seen = set()
    with path.open("rb") as handle:
        raw = CompressedStream(handle)
        with gzip.GzipFile(fileobj=raw, mode="rb") as f:
            for _ in range(21315):
                header = f.readline(4096)
                if not header:
                    if expected is not None:
                        require(raw.digest.hexdigest() == expected, "File digest mismatch")
                    return
                require(header.endswith(b"\n"), "Oversized record")
                r = json.loads(header, object_pairs_hook=fields)
                key = tuple(r[k] for k in ("model", "nu10", "level", "start", "trial"))
                require(key not in seen and type(key[0]) is str and len(key[0]) < 64
                        and all(type(v) is int for v in key[1:]) and 0 <= key[2] <= 5, "Duplicate or invalid key")
                for label in MATERIAL+("beta", "mf"):
                    value = r.get(label)
                    require(type(value) is str and re.fullmatch(r"-?[0-9]{1,120}(/[1-9][0-9]{0,119})?", value)
                            and str(Q(value)) == value, "Expected canonical rational "+label)
                require(type(r.get("source")) is str and type(r.get("witness")) is str, "Missing label")
                seen.add(key)
                buf = f.read(BLOCK)
                require(len(buf) == BLOCK, "Incomplete center")
                yield r, buf
            raise ArithmeticError("Too many records")


def run(path, full, expected=None):
    count, minima, grids, ground = Counter(), {}, Counter(), set()
    params, trajectories, centers = set(), [], []
    for row, buf in records(path, expected):
        method = row["method"]
        bound = test(row, buf).l
        desc = "%s %s %d %s" % (row["model"], row["nu10"], row["level"], method)
        require(bound > 0, "Witness failed: "+desc)
        count[method] += 1
        grids[row["level"]] += 1
        ground.add((row["model"], row["nu10"]))
        params.add(tuple(row[k] for k in ("model", "nu10")+MATERIAL))
        trajectories.append(tuple(row[k] for k in ("model", "nu10", "level", "start", "trial", "source")))
        centers.append(trajectories[-1]+(row["mf"], row["prefix"]))
        minima[method] = min(minima.get(method, (bound, desc)), (bound, desc))
    require(count, "Empty input")
    if full:
        require(inventory(params) == PUBLIC_KEYS, "Changed published keys or model parameters")
        require(inventory(trajectories) == TRAJECTORIES, "Incorrect trajectory catalog")
        require(inventory(centers) == CENTERS, "Different frequency centers or chemical potentials")
        require(set(count) == set(METHODS) and len(ground) == 3444 and len({k[0] for k in ground}) == 86
                and [grids[j] for j in range(6)] == [3551, 3551, 3544, 3544, 3562, 3562], "Missing coverage")
    return dict(total=sum(count.values()), methods=dict(count), counts=dict(grids), keys=len(ground),
                public_digest=inventory(params), trajectory_digest=inventory(trajectories), center_digest=inventory(centers),
                minima={k: [str(v), key] for k, (v, key) in minima.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--full", action="store_true", help="Require all 21,314 records and six levels")
    p.add_argument("--sha256", help="Expected compressed file hash from a separate trusted source")
    a = p.parse_args()
    print(json.dumps(run(a.file, a.full, a.sha256), indent=2))


if __name__ == "__main__":
    main()
