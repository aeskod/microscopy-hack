"""Reconstruct orbital charge and imaginary-time weight from saved THF inputs."""
import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
from itertools import pairwise, product
import json
from pathlib import Path

import numpy as np
from scipy.special import zeta
from scipy.stats import t

from cascade_science.ipt_reference import moment
from cascade_science.thf_reference import Lattice, Model, hamiltonian, mesh


MODELS = {"A": "th1.02_xi10_eps6", "B": "th1.00_xi10_eps7", "C": "th1.00_xi10_eps10",
          "D": "th1.08_xi10_eps4", "R": "th1.06_xi10_eps6"}
FILLINGS = (2.7, 2.8, 2.9, 3.0, 3.1)
CHARGE = ("static", "segments", "c_trace", "c_16")
OBSERVABLES = ("segments", "c_trace", "c_16", "f_mid", "f_mid8", "c_mid")


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def config(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def write(out, filename, table):
    with (out / filename).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def frequencies(beta, size):
    return 2j * np.pi / beta * (np.arange(size) + .5)


def static_charge(nu, mf, mc, p):
    return nu - (mf - mc - (p.v - p.w) * nu) / (2 * p.w - p.v)


@dataclass
class DenseTrace:
    h: np.ndarray
    w: np.ndarray
    beta: float
    gamma: float

    def trace(self, f, c):
        """Invert each six-band matrix and average orbital traces."""
        result = np.empty((len(f), 2), complex)
        for start in range(0, len(f), 32):
            section = slice(start, start + 32)
            items = np.column_stack([f[section]] * 2 + [c[section]] * 4)
            inverse = np.linalg.inv(items[:, None, :, None] * np.eye(6) - self.h)
            diag = np.einsum("tkii,k->ti", inverse, self.w)
            result[section] = np.column_stack([diag[:, :2].mean(1), diag[:, 2:].mean(1)])
        return result

    def moments(self, level, mc, mass):
        effective = self.h - np.diag([level] * 2 + [mc + 1j*self.gamma] * 4)
        squared = effective @ effective
        cubed = squared @ effective
        c_first, c_second, c_third = [
            np.einsum("kii,k->i", x, self.w)[2:].mean() for x in (effective, squared, cubed)
        ]
        f_second = np.einsum("kii,k->i", squared, self.w)[:2].mean().real + mass
        return f_second, c_first, c_second, c_third

    def c_charge(self, gc, moments):
        size = len(gc)
        powers = np.arange(2, 5)
        tail = np.dot(moments[1:], zeta(powers, size + .5)
                      / (2j * np.pi / self.beta) ** powers)
        return 32 / self.beta * (gc.sum().real + tail.real)

    def midpoint(self, g, second, first=0j):
        """Return -beta G(beta/2)/pi with its analytic asymptote restored."""
        z = frequencies(self.beta, len(g))
        signs = 1 - 2 * (np.arange(len(g)) % 2)
        # With constant damping the c 1/z^2 coefficient is complex at positive
        # frequencies. Its alternating series at tau=beta/2 sums to Catalan/π².
        catalan = 0.915965594177219
        gtau = (-.5 + second.real * self.beta**2 / 16
                - 2 * self.beta * catalan * first.imag / np.pi**2
                + 2 / self.beta * np.dot(signs, (g - 1/z - first/z**2 - second.real/z**3).imag))
        return -self.beta / np.pi * gtau


def interval(values, repeats, chains):
    """Larger of independent-chain and independent-repeat standard errors."""
    mean = values.mean(axis=(0, 1))
    rep_se = values.mean(axis=1).std(axis=0, ddof=1) / np.sqrt(repeats)
    chain_se = values.reshape(repeats*chains, -1).std(axis=0, ddof=1) / np.sqrt(repeats*chains)
    se = np.maximum(rep_se, chain_se)
    return mean, se, t.ppf(.975, min(repeats, chains) - 1) * se


def c_and_mid(dense, green, delta, inv_base, cb, g_base, moments):
    """Use raw impurity Dyson inversion only on frequencies sampled by CT-HYB."""
    n = len(green)
    f = (1 / green).copy()
    f += delta[:n]
    fg = g_base.copy()
    fg[:n, 0] = green
    fg[:n, 1] = dense.trace(f, cb[:n])[:, 1]
    q = dense.c_charge(fg[:, 1], moments)
    fc = fg[:, 1].copy()
    fc[16:n] = g_base[16:n, 1]
    q16 = dense.c_charge(fc, moments)
    ff = fg[:, 0].copy()
    ff[8:n] = 1 / (inv_base[8:n] - delta[8:n])
    return (q, q16, dense.midpoint(fg[:, 0], moments[0]),
            dense.midpoint(ff, moments[0]), dense.midpoint(fg[:, 1], moments[2], moments[1]))


def verify_frozen(p, folder, run, nu):
    with np.load(folder / "frozen.npz", allow_pickle=False) as x:
        mf, mc, delta, bath = (x[k] for k in ("mu_f", "mu_c", "delta", "bath"))
        if float(x["nu"]) != nu or len(delta) != run["settings"]["size"]:
            raise ValueError(f"Frozen trajectory grid mismatch at {folder}")
    rows_held = [r for r in rows(folder / "steps.csv") if r["held_out"] == "True"]
    if len(rows_held) != run["verify"] or len(rows_held) < 2:
        raise ValueError(f"Missing held-out measurements at {folder}")
    raw, green, qtime, ddelta, dg = [], [], [], [], []
    for row in rows_held:
        path = folder / f"step_{int(row['step']):03d}.npz"
        with np.load(path, allow_pickle=False) as x:
            if any(not np.array_equal(x[k], v) for k, v in
                   (("nu", nu), ("mu_f_in", mf), ("mu_c_in", mc), ("delta_in", delta), ("bath_in", bath))):
                raise ValueError(f"Held-out measurement did not use the frozen medium at {path}")
            raw.append(x["samples"].mean(axis=1))
            green.append(x["green"].mean(axis=1))
            qtime.append(x["charge2"].mean())
            ddelta.append(x["delta_out"] - delta)
            dg.append(x["dg"])
        if not np.allclose(raw[-1].mean(axis=0)[:2], [float(row[k]) for k in ("n", "pair")]):
            raise ValueError(f"Segment count disagrees with replay metadata at {path}")
    avg = lambda key: float(np.mean([float(r[key]) for r in rows_held]))
    r_charge = avg("dcharge")
    r_h = avg("dhartree")
    d_delta = abs(np.mean(ddelta, axis=0)).max()
    d_green = abs(np.mean(dg, axis=0)).max()
    d_f = avg("dnf_proj")
    q_ct = np.array(raw)
    number, pair = q_ct[:, :, :2].mean(axis=(0, 1))
    n = 8 * number
    time_var = np.mean(qtime) - n*n
    equal_var = n + 56 * pair - n*n
    if time_var < 0 or time_var > equal_var + 1e-9:
        raise ValueError(f"Invalid charge variance at {folder}")
    if abs(r_h - (2*p.w-p.v)*(static_charge(nu, mf, mc, p) - (nu+4-n))) > 1e-9:
        raise ValueError(f"Hartree sign or normalization mismatch at {folder}")
    checks = dict(r_charge=r_charge, r_h=r_h, d_delta=d_delta, d_green=d_green, d_f=d_f,
                  chi_time=run["settings"]["beta"]*time_var, var_equal=equal_var, projected_c=avg("vc"),
                  verified=abs(r_charge) < .015 and abs(r_h) < .5 and d_delta < .075
                  and d_green < .005 and abs(d_f) < .003)
    return float(mf), float(mc), delta, q_ct, np.array(green), checks


def ct_point(p, dense, folder, run, nu):
    mf, mc, delta, samples, greens, checks = verify_frozen(p, folder, run, nu)
    if not np.isfinite(greens).all() or np.any(greens.imag >= 0):
        raise ValueError(f"Unexpected raw impurity Green function at {folder}")
    n, pair = samples[:, :, :2].mean(axis=(0, 1))
    level = mf - 7*p.u*(n-.5)
    mass = moment(n, pair, p.u)
    moments = dense.moments(level, mc, mass)
    z = frequencies(dense.beta, 1024)
    inv_base, cb = z + level - mass/z, z + mc + 1j*dense.gamma
    base = dense.trace(inv_base, cb)
    baseline_tail = abs(dense.c_charge(base[:, 1], moments) - dense.c_charge(base[:512, 1], moments))
    # For nonlinear observables, form delete-one-chain pseudovalues within each
    # replicate. The shared large-frequency baseline is a sensitivity choice.
    repeats, chains, _ = greens.shape
    pseudo = np.empty((repeats, chains, len(OBSERVABLES)))
    for i, group in enumerate(greens):
        mean = group.mean(axis=0)
        selected = np.asarray(c_and_mid(dense, mean, delta, inv_base, cb, base, moments))
        pseudo[i, :, 0] = nu + 4 - 8*samples[i, :, 0]
        for j, single in enumerate(group):
            drop = np.asarray(c_and_mid(dense, (chains*mean-single)/(chains-1),
                                       delta, inv_base, cb, base, moments))
            pseudo[i, j, 1:] = chains*selected - (chains-1)*drop
    mean, se, half = interval(pseudo, repeats, chains)
    result = dict(mu_f=mf, mu_c=mc, static=static_charge(nu, mf, mc, p),
                  tail_error=baseline_tail, seed=run["seed"], repeats=repeats, chains=chains, **checks)
    result.update({key: value for key, value in zip(OBSERVABLES, mean, strict=True)})
    result["static_se"] = result["static_half"] = 0.
    for key, error, width in zip(OBSERVABLES, se, half, strict=True):
        result[key+"_se"] = error
        result[key+"_half"] = width
    return result


def ipt_points(p, dense, root, model, name):
    source = root / "nested" / name
    table = [r for r in rows(source / "steps.csv")
             if int(r["length"]) == 6 and float(r["nu"]) in FILLINGS]
    by_state = {}
    with np.load(source / "states.npz", allow_pickle=False) as data:
        for level in (0, 1):
            sigmas = data[str(level)]
            for r in table:
                if int(r["level"]) != level:
                    continue
                nu, idx = float(r["nu"]), int(r["index"])
                sigma = sigmas[idx]
                beta, gamma = dense.beta, dense.gamma
                mc, mf, vf = float(r["mu_c"]), float(r["mu_f"]), nu - float(r["shift"])/p.w
                eff = mf - 7*p.u*vf/8
                z = frequencies(beta, len(sigma))
                gf, gc = dense.trace(z+eff-sigma, z+mc+1j*gamma).T
                moments = dense.moments(eff, mc, float(r["moment"]))
                qs = static_charge(nu, mf, mc, p)
                qc = dense.c_charge(gc, moments)
                if max(abs(gc[0].imag) if gc[0].imag > 0 else 0.,
                       abs(gf[0]-complex(float(r["gf0_re"]), float(r["gf0_im"]))),
                       abs(qc-qs), abs(qs - (nu-vf))) > 1e-6:
                    raise ValueError(f"IPT replay disagrees at {name}, grid {level}, root {idx}")
                by_state[level, idx] = dict(model=model, level=level, nu=nu, index=idx,
                                            origin=r["src"], excluded=r["excluded"] == "True",
                                            static=qs, c_trace=qc, f_mid=dense.midpoint(gf, moments[0]),
                                            c_mid=dense.midpoint(gc, moments[2], moments[1]),
                                            axis_low=False, axis_high=False)
    for level, branch in product((0, 1), ("low", "high")):
        axis = root / f"third_axis{level}" / f"{model}_{branch}"
        for row in rows(axis / "axis.csv"):
            idx = int(row["index"])
            selected = by_state[level, idx]
            nu = float(row["nu"])
            with np.load(axis / f"nu_{nu:+.4f}.npz", allow_pickle=False) as a:
                if (abs(nu-float(a["vf"])-selected["static"]) > 1e-6 or nu != selected["nu"]
                        or len(a["sigma"]) != (512 << level)):
                    raise ValueError("IPT axis does not match the nested root")
            selected["axis_"+branch] = True
    return list(by_state.values())


def endpoint_rows(table, model, nu):
    return [r for r in table if r["model"] == model and r["nu"] == nu]


def differences(ct, ipt):
    ct_steps, ipt_steps, summary = [], [], []
    for model, (lo, hi) in product(MODELS, pairwise(FILLINGS)):
        block = []
        for x, y in product(endpoint_rows(ct, model, lo), endpoint_rows(ct, model, hi)):
            base = dict(model=model, lo=lo, hi=hi, start_lo=x["start"], start_hi=y["start"],
                        stage_lo=x["stage"], stage_hi=y["stage"], verified=x["verified"] and y["verified"])
            for key in (*CHARGE, "f_mid", "f_mid8", "c_mid"):
                delta = y[key] - x[key]
                half = y[key+"_half"] + x[key+"_half"]
                if key in ("c_trace", "c_16"):
                    half += x["tail_error"] + y["tail_error"]
                block.append(dict(**base, method=key, delta=delta, half=half,
                                  lower=delta-half, upper=delta+half))
        ct_steps.extend(block)
        charge = [r for r in block if r["method"] in CHARGE]
        static = [r for r in block if r["method"] == "static"]
        low, high = min(r["lower"] for r in charge), max(r["upper"] for r in charge)
        value_min, value_max = min(r["delta"] for r in charge), max(r["delta"] for r in charge)
        attempts = []
        for level in (0, 1):
            left = [r for r in endpoint_rows(ipt, model, lo) if r["level"] == level]
            right = [r for r in endpoint_rows(ipt, model, hi) if r["level"] == level]
            if not left or not right:
                raise ValueError("Missing same-grid IPT endpoints")
            for x, y in product(left, right):
                entry = dict(model=model, lo=lo, hi=hi, level=level, root_lo=x["index"],
                             root_hi=y["index"], both_primary=x["axis_low"] and y["axis_low"],
                             excluded=x["excluded"] or y["excluded"],
                             c_static=y["static"]-x["static"], c_trace=y["c_trace"]-x["c_trace"],
                             f_mid=y["f_mid"]-x["f_mid"], c_mid=y["c_mid"]-x["c_mid"])
                attempts.append(entry)
        ipt_steps.extend(attempts)
        ipt_min = min(r["c_static"] for r in attempts)
        ipt_max = max(r["c_static"] for r in attempts)
        summary.append(dict(model=model, lo=lo, hi=hi, ct_low=low, ct_high=high, ct_point_min=value_min,
                            ct_point_max=value_max, max_ct_half=max(r["half"] for r in charge),
                            static_low=min(r["delta"] for r in static), static_high=max(r["delta"] for r in static),
                            ipt_low=ipt_min, ipt_high=ipt_max, opposite_sign=low > 0 > ipt_max
                            or high < 0 < ipt_min, verified=all(r["verified"] for r in block),
                            n_level0=sum(r["level"] == 0 for r in attempts),
                            n_level1=sum(r["level"] == 1 for r in attempts),
                            n_certified_excluded=sum(r["excluded"] for r in attempts)))
    return ct_steps, ipt_steps, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    a = ap.parse_args()
    ct, ipt, provenance = [], [], []
    for code, name in MODELS.items():
        config0 = config(a.root / "third_axis0" / f"{code}_low" / "run.json")["settings"]
        p = Model(**config0["parameters"])
        k, w = mesh(p, 6)
        full = DenseTrace(hamiltonian(p, k), w, config0["beta"], 1.)
        lat = Lattice(full.h, full.w)
        dense = DenseTrace(lat.h, lat.weights, full.beta, full.gamma)
        z = frequencies(full.beta, 16)
        np.testing.assert_allclose(dense.trace(z - 3., z + 17. + 1j),
                                   full.trace(z - 3., z + 17. + 1j), atol=1e-13, rtol=0)
        ipt.extend(ipt_points(p, dense, a.root, code, name))
        for stage, start in product(("third_ct", "third_deep"), ("low", "high")):
            targets = FILLINGS if (stage, start) == ("third_ct", "low") else (2.9,)
            level = int(stage == "third_deep")
            for nu in targets:
                folder = a.root / stage / f"{code}_{start}" / f"{nu:+.4f}"
                doc = config(folder / "run.json")
                cfg = doc["settings"]
                solver = cfg["settings"]
                if (solver["model"] != name or solver["length"] != 6 or solver["gamma"] != 1.
                        or solver["temperature"] != 11.6 or solver["beta"] != dense.beta
                        or solver["parameters"] != config0["parameters"] or not cfg["enforce"]
                        or solver["source_sha256"] != config0["source_sha256"]):
                    raise ValueError(f"Mismatched lmf setting at {folder}")
                axis = a.root / f"third_axis{level}" / f"{code}_{start}" / f"nu_{nu:+.4f}.npz"
                if cfg["axis_hash"] != digest(axis):
                    raise ValueError(f"Saved IPT start differs from trajectory input at {folder}")
                result = ct_point(p, dense, folder, cfg, nu)
                ct.append(dict(model=code, stage=stage, start=start, nu=nu, **result))
                provenance.append(dict(path=str(folder), source=solver["source_sha256"], seed=cfg["seed"],
                                       axis_sha256=cfg["axis_hash"], frozen_sha256=digest(folder/"frozen.npz"),
                                       revision=doc["revision"], data=doc["data"]))
        print(code, "finished", flush=True)
    ct_steps, ipt_steps, summary = differences(ct, ipt)
    write(a.out, "ct_points.csv", ct)
    write(a.out, "ct_steps.csv", ct_steps)
    write(a.out, "ipt_roots.csv", ipt)
    write(a.out, "ipt_steps.csv", ipt_steps)
    write(a.out, "summary.csv", summary)
    with (a.out / "provenance.json").open("x") as stream:
        json.dump(provenance, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
