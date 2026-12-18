"""Check atomic derivatives by independent diagonalization and a discrete IPT convolution."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cascade_science.atomic_chain import Chain
from cascade_science.atomic_mirror import AtomicMirror
from cascade_science.exact_impurity import solve
from cascade_science.ipt_reference import moment, two_level
from cascade_science.pole_response import one_sided
from science_ipt_runs import prepare
from science_ipt_weights import write_csv


ASYMMETRIC = AtomicMirror(3, 2., .375, .25)
CASES = [
    AtomicMirror(2, 2., 0., .25),
    AtomicMirror(2, 2., 0., .5),
    AtomicMirror(2, 2., 0., 0.),
    AtomicMirror(2, 2., .375, .25),
    ASYMMETRIC,
    AtomicMirror(3, 2., .375, ASYMMETRIC.aux),
    AtomicMirror(3, 2., 0., 0.),
    AtomicMirror(4, 2., -.375, .25),
    AtomicMirror(4, 2., -.375, -.125),
    AtomicMirror(8, 2., 1.375, .375),
    AtomicMirror(8, .5, .375, .375),
    AtomicMirror(8, 2., 0., .25),
    AtomicMirror(8, 2., 0., 0.),
    AtomicMirror(8, 2., 0., .5),
    AtomicMirror(8, 2., -1.375, -.375),
]
STEP = 1.e-4
POLE_STEP = 2.e-6
NODES = 64
INDICES = list(range(11))


def masses(h):
    return np.r_[0., h/np.array([8, 4, 2, 1])]


def targets(q):
    """Isolated mirrors and the total leading Laurent coefficient at R."""
    order, true, ipt, bound = q.direct_pole()
    rows = [dict(kind="direct", k=-1, x=q.bath, order=order, exact=true, ipt=ipt)]
    reflected = 2*q.aux-q.bath
    for k, x in enumerate(q.mirrors):
        if x != q.bath and x not in q.levels:
            rows.append(dict(kind="mirror", k=k, x=x, order=1, exact=q.mirror_weight(k),
                             ipt=q.ipt_mirror_weight() if x == reflected else 0.))
    if reflected not in np.r_[q.bath, q.levels, q.mirrors]:
        rows.append(dict(kind="ipt", k=-1, x=reflected, order=1, exact=0., ipt=q.ipt_mirror_weight()))
    if bound is not None and (bound <= 0 or true-ipt < bound-1.e-11):
        raise ArithmeticError("Direct residue gap below the analytical bound")
    points = np.unique(np.r_[q.bath, q.levels, q.mirrors, reflected])
    for row in rows:
        x = row["x"]
        row["radius"] = min(.25, .3*min(abs(points[points != x]-x)))
    return rows, bound


def sweep(q, case):
    rows, bound = targets(q)
    x, r, order = [np.array([row[key] for row in rows])[:, None] for key in ("x", "radius", "order")]
    # Positive semicircle with midpoint nodes. The other half is its conjugate.
    dz = r*np.exp(1j*(2*np.arange(NODES//2)+1)*np.pi/NODES)
    z = 1j*(2*np.array(INDICES)+1)*np.pi/q.beta
    path = np.r_[z, (x+dz).ravel()]
    atom = Chain.build(q.beta, 1., q.mu, q.flavors)

    def contour(values):
        return np.mean((values.reshape(dz.shape)*dz**order).real, axis=1)

    def sample(w):
        v = np.sqrt(w)
        ref = solve(q.flavors, q.beta, 1., q.mu, q.bath, v)
        c = moment(ref.n, ref.pair, 1., q.flavors)
        # At every mass refit the auxiliary level and sum all eight terms.
        m, second = two_level(path, q.beta, 1., q.bath, v, ref.n, q.flavors)
        p = second/((q.flavors-1)*ref.n*(1-ref.n))
        sigma = c*p/(1+atom.correction(path, m, 0.)*p)
        ipt = 1/(path+q.mu-(q.flavors-1)*(ref.n-.5)-w/(path-q.bath)-sigma)
        # For ED use only the raw transitions, independent of contour quadrature.
        offset = ref.poles-x
        poles = ((np.abs(offset) < r)*offset**(order-1))@ref.weights
        return np.r_[ref.log_partition, ref.n, ref.pair, c, ref.green(z), ipt[:len(z)],
                     poles, contour(ipt[len(z):])]

    # Isolated weights vanish at w=0, so their slopes tolerate a much
    # smaller step than finite differences of nonzero static quantities.
    base = sample(0.)
    linear, sensitivity, _ = one_sided([base, *map(sample, masses(STEP)[1:])], STEP)
    pole, refinement, _ = one_sided([base, *map(sample, masses(POLE_STEP)[1:])], POLE_STEP)
    actual, approx = q.response(z)
    head = np.r_[q.statics, actual, approx]
    err = abs(linear[:len(head)]-head)
    gap = abs(actual-approx)
    info = dict(case=case, **asdict(q), n=q.n, aux=q.aux)
    summary = dict(**info, nprime=q.statics[1], pairprime=q.statics[2], cprime=q.statics[3],
                   first_exact_re=actual[0].real, first_exact_im=actual[0].imag,
                   first_ipt_re=approx[0].real, first_ipt_im=approx[0].imag,
                   first_gap=gap[0], max_gap=max(gap), static_error=max(err[:4]),
                   exact_error=max(err[4:4+len(z)]), ipt_error=max(err[4+len(z):]),
                   step_change=max(sensitivity[:len(head)]), direct_bound=bound)
    measured = pole[len(head):].real.reshape(2, -1)
    change = refinement[len(head):].reshape(2, -1)
    curves = np.array([contour(v) for v in q.response(x+dz)])
    output = []
    for k, row in enumerate(rows):
        target = np.array([row["exact"], row["ipt"]])
        output.append(dict(**info, **row, exact_ed=measured[0, k], ipt_convolution=measured[1, k],
                           exact_error=abs(target[0]-measured[0, k]), ipt_error=abs(target[1]-measured[1, k]),
                           contour_error=max(abs(curves[:, k]-target)), step_change=max(change[:, k])))
    for row in [summary, *output]:
        if not all(np.isfinite(v) for v in row.values() if v is not None and not isinstance(v, str)):
            raise ArithmeticError("Nonfinite derivative or pole estimate")
    return summary, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.out, cases=[asdict(q) for q in CASES], units="U", masses=list(masses(STEP)), seed=None,
            pole_masses=list(masses(POLE_STEP)), indices=INDICES, contour_nodes=NODES, eta=0.,
            inputs="exact n, pair at each mass")
    summaries, poles = [], []
    for case, q in enumerate(CASES):
        summary, rows = sweep(q, case)
        summaries.append(summary)
        poles.extend(rows)
    for name, rows in [("response", summaries), ("poles", poles)]:
        write_csv(args.out/(name+".csv"), rows)
        print(name, len(rows), {k: max(row[k] for row in rows)
                               for k in rows[0] if k.endswith("_error") or k == "step_change"})


if __name__ == "__main__":
    main()
