"""Sign certificate for nine exact-impurity THF-DMFT fixed points.

Counterexample with the control electrostatics and temperature but a
deliberately weak and narrow one-body lattice. No Matsubara cutoff.
"""
from fractions import Fraction as Q
from math import comb

from .ipt_box import I, ONE, SCALE, exp_interval

BETA = Q(4505353749043757, 4503599627370496)
U = Q("58.16")
W = Q("47.955")
V = Q("49.25344797926163")
FEEDBACK = 2*W-V
SLOPE = Q(".26")
HEIGHT = Q(".02")
FACES = tuple(map(Q, (".4", ".8", "1.25", "1.98", "2.2")))
LINK = Q(".001")
BAND = Q(".001")
DAMPING = Q(".001")


def atomic_charge(x, r):
    """Thermal charge relative to half filling at beta*mu_c = r - slope*x."""
    field = r+(BETA*FEEDBACK-SLOPE)*x
    terms = []
    for j in range(-4, 5):
        a = j*field-BETA*U*j*j/2
        terms.append((j, exp_interval(I.of(a))*comb(8, j+4)))
    return sum(j*t for j, t in terms)/sum(t for j, t in terms)


def free_c_charge(t):
    """16*(logistic(t)-1/2)."""
    h = exp_interval(I.of(t))
    return 8*(h-1)/(h+1)


def signed_margin(enclosure, sign):
    if sign not in (-1, 1):
        raise ValueError("Use one of the two signs")
    return Q((sign*enclosure).a, SCALE)


def certificate(parts=1024, link=LINK, band=BAND, gamma=DAMPING):
    """Return exact lower bounds, not estimates of the locations of zeros."""
    if (type(parts) is not int or not 16 <= parts <= 65536
            or any(not isinstance(v, Q) or v < 0 for v in (link, band, gamma))):
        raise ValueError("Require a finite partition and nonnegative rational bounds")
    # An occupation is a projector. Integrate K over imaginary time before
    # applying the centered Gibbs variation bound. For c use the Schur block.
    loss_f = 32*(BETA*link)**2
    loss_c = 4*BETA*(band+gamma+BETA*link**2/3)
    x = tuple(-u for u in reversed(FACES))+FACES
    faces = []
    for i, a in enumerate(x):
        sign = (-1)**i
        # Monotonicity of the atomic charge in the local field.
        r = -sign*HEIGHT
        margin = signed_margin(atomic_charge(a, r)-I.of(a), sign)
        faces.append((a, sign, margin, margin-loss_f))
    c = []
    for sign in (-1, 1):
        margin = None
        left = x[0]
        for i in range(1, parts+1):
            right = x[0]+(x[-1]-x[0])*i/parts
            at = right if sign > 0 else left
            charge = free_c_charge(sign*HEIGHT-SLOPE*at)
            value = signed_margin(charge+I.of(left, right), sign)
            margin = value if margin is None else min(margin, value)
            left = right
        c.append((sign*HEIGHT, sign, margin, margin-loss_c))
    if not all(row[-1] > 0 for row in faces+c):
        raise ArithmeticError("Unable to separate signs over the closed faces")
    return faces, c, loss_f, loss_c
