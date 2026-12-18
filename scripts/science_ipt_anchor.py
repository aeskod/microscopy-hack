"""Unfold the feedback through the atomic chemical potential of modified IPT."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from cascade_science.thf_reference import Problem
from science_ipt_axis import configuration
from science_ipt_runs import CONTROL, KB, prepare, json_dump
from science_ipt_weights import write_csv


class PinnedAtom(Problem):
    anchor = None

    def atomic_shift(self, mu_f, hf):
        # Both arguments of b are changed, keeping their difference fixed.
        return self.anchor - mu_f


def curve(pinned, original, nu, anchors, out):
    cache, samples, brackets, failures = {}, [], [], []

    def evaluate(anchor):
        if anchor not in cache:
            pinned.anchor = anchor
            near = cache[min(cache, key=lambda v: abs(anchor-v))][0] if cache else None
            for seed, mix in ((near, .32), (None, .15), (near, .08)):
                try:
                    state, row, _ = pinned.solve(nu, seed, tol=2e-8, mix=mix, maxit=240)
                except (ValueError, FloatingPointError, RuntimeError):
                    continue
                if row["converged"]:
                    cache[anchor] = state, row
                    break
            else:
                failures.append(float(anchor))
                raise ValueError(f"Failed to solve pinned problem at {anchor}")
        return cache[anchor][1]["mu"] - anchor

    prev = None
    for a in anchors:
        try:
            r = evaluate(a)
        except ValueError:
            prev = None
            continue
        samples.append(dict(anchor=a, residual=r, **cache[a][1]))
        if prev is not None and r*evaluate(prev) <= 0:
            brackets.append(sorted((a, prev)))
        prev = a
    write_csv(out / f"curve_{nu:.4f}.csv", samples)
    roots, rejected = [], []
    for left, right in brackets:
        try:
            a = brentq(evaluate, left, right, xtol=1e-10)
            r = evaluate(a)
            state, _ = cache[a]
            _, row = original.step(nu, state)
            if max(abs(r), row["ds"], 40*row["dvf"]) > 1e-6:
                rejected.append([left, right])
                continue
            slope = 1 + (evaluate(a+.001)-evaluate(a-.001))/.002
            record = dict(anchor=a, slope=slope, anchor_error=r, **row)
            np.savez_compressed(out / f"root_{nu:.4f}_{len(roots)}.npz", **vars(state))
            roots.append(record)
            print(nu, *(round(record[k], 8) for k in
                        ("mu", "slope", "margin", "nf", "ds", "dvf")), flush=True)
        except (ValueError, RuntimeError):
            rejected.append([left, right])
    return dict(nu=nu, roots=roots, failures=failures, rejected=rejected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", choices=[CONTROL, "rai"], default=CONTROL)
    parser.add_argument("--qmc", type=Path, default=Path("outputs/qmc"))
    parser.add_argument("--length", type=int, default=6)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--gamma", type=float, default=1.)
    parser.add_argument("--targets", nargs="+", type=float, default=[2.7, 2.8, 2.9, 3.])
    parser.add_argument("--reverse", action="store_true")
    a = parser.parse_args()
    p, lat, hashes = configuration(a.model, a.length, a.qmc)
    beta = 1. if a.model == "rai" else 1/(11.6*KB)
    anchors = np.r_[np.arange(144., 151., .125), np.arange(151., 162., .5), np.arange(162., 181.)]
    if a.reverse:
        anchors = anchors[::-1]
    prepare(a.out, beta=beta, hashes=hashes, anchors=anchors.tolist(),
            **{k: v for k, v in vars(a).items() if k not in ("out", "qmc")})
    pinned = PinnedAtom(p, lat, beta, a.size, a.gamma)
    original = Problem(p, lat, beta, a.size, a.gamma)
    json_dump(a.out / "roots.json", [curve(pinned, original, nu, anchors, a.out) for nu in a.targets])


if __name__ == "__main__":
    main()
