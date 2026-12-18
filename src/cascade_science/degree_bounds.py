"""Verify that no homotopy zero intersects a face of the continuation cylinder."""
from fractions import Fraction as Q

import numpy as np

from .affine_disks import U

INV = 1 << 60


def rows(affines, radii, anchor=False):
    """Numerators of [Jacobian in normalized variables, constant, remainder]."""
    p = len(radii)
    if len(affines) != p:
        raise ValueError("Nonsquare residual")
    check = 4 if anchor else p
    a = np.zeros((check, check+2), dtype=object)
    b = a.copy()
    for j, v in enumerate(affines[:check]):
        if v.y != 0 or len(v.d) != p or any(im for r, im in v.d):
            raise ValueError("One real residual per real variable required")
        values = [r for r, im in v.d[:check]]+[v.x]
        if j < 4:
            a[j] = values+[v.err]
        else:
            a[j, j] = radii[j]
            b[j] = [-n for n in values]+[v.err]
    return a, b


def check(a, b, l, r):
    """Use an approximate inverse proposal, then integer-only acceptance tests."""
    if not Q(0) <= l <= r <= Q(1):
        raise ValueError("Invalid homotopy segment")
    n = len(a)
    mid = (l+r)/2
    j = (a[:, :n]*mid.denominator+b[:, :n]*mid.numerator)
    trial = np.linalg.inv(np.asarray(j, dtype=float)/float(U*mid.denominator))
    inv = np.array([[round(float(v)*INV) for v in row] for row in trial], dtype=object)
    values = []
    for t in (l, r):
        coeff = a*t.denominator+b*t.numerator
        den = INV*U*t.denominator
        residual = np.eye(n, dtype=object)*den-inv@coeff[:, :n]
        normalization = abs(residual).sum(axis=1)
        constant = abs(inv@coeff[:, n])
        radius = abs(inv)@coeff[:, n+1]
        total = normalization+constant+radius
        values.append(dict(t=str(t), linear=list(normalization), center=list(constant),
                           error=list(radius), numerator=list(total), denominator=den,
                           ok=bool(max(total) < den)))
    return dict(inverse=inv.tolist(), ends=values, ok=all(x["ok"] for x in values))


def index_test(equations, updated, radii, depth=9, probe=False):
    if type(depth) is not int or not 0 <= depth <= 15:
        raise ValueError("Invalid depth")
    functions = equations+updated
    anchor = check(*rows(functions, radii, True), Q(0), Q(0))
    a, b = rows(functions, radii)
    spans, pending = [], [(Q(0), Q(1), 0)]
    if probe:
        spans = [check(a, b, t, t) for t in (Q(0), Q(1, 2), Q(1))]
        return anchor, spans, False
    while pending:
        l, r, k = pending.pop()
        check_span = check(a, b, l, r)
        if check_span["ok"] or k == depth:
            spans.append(check_span)
            if not check_span["ok"]:
                break
        else:
            mid = (l+r)/2
            pending.extend([(mid, r, k+1), (l, mid, k+1)])
    start = Q(0)
    for span in spans:
        lo, hi = (Q(p["t"]) for p in span["ends"])
        if lo != start or hi <= lo:
            raise ArithmeticError("Invalid parameter cover")
        start = hi
    ok = (start == 1 and anchor["ok"] and all(s["ok"] for s in spans))
    return anchor, spans, ok
