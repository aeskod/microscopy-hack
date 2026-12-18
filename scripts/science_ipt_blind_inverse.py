"""Blind transfer of STM shape through one-dimensional spectral-weight transport."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid

from science_ipt_impact import fetch
from science_ipt_observable_bank import ENERGY, NU
from science_ipt_qmc_data import cross
from science_ipt_runs import data_path, digest
from science_ipt_stm_predict import state_bank
from science_ipt_stm_repeat import DEVICES, operator


LEVELS = ("cpu", "fp64", "quarter", "eighth")
SCANS = ("low", "high", "b", "a")
STEP = .0125


def cdf(values, e):
    """Define a probability density over the crop after removing a constant floor."""
    mass = values - values.min(axis=-1, keepdims=True)
    integral = cumulative_trapezoid(mass, x=e, axis=-1, initial=0.)
    area = integral[..., -1:]
    if not np.all(area > 0.):
        raise ValueError("Flat or nonfinite spectral row")
    return integral / area


def shape_loss(a, b, e):
    return np.trapezoid(abs(a-b), e, axis=-1).mean(axis=-1)


def stencil(x, use):
    # The registered axis retains its original values even if some fillings are absent.
    grid = np.rint(10*x).astype(int)
    near = np.minimum(abs(grid-20), abs(grid-30)) <= 1
    adjacent = (np.diff(grid)[:-1] == 1) & (np.diff(grid)[1:] == 1)
    active = use[:-2] & use[1:-1] & use[2:]
    centers = np.flatnonzero(near[1:-1] & adjacent & active) + 1
    if not len(centers):
        raise ValueError("No complete local stencil in held-out block")
    return centers


def curvature(value, centers):
    return value[..., centers, :] - .5*(value[..., centers-1, :] + value[..., centers+1, :])


def metrics(a, b, e, use, centers):
    return {
        "shape": float(shape_loss(a[use], b[use], e)),
        "curvature": float(shape_loss(curvature(a, centers), curvature(b, centers), e)),
    }


def interpolate(x, values, knots, target):
    return np.stack([np.interp(target, x[knots], col) for col in values[knots].T], axis=-1)


def load_inputs(profiles, bank_root, bank6):
    with np.load(profiles, allow_pickle=False) as p:
        x, e = p["x"], p["e"]
        scans = {k: p[k] for k in SCANS}
    at = np.flatnonzero(np.isin(NU, x))
    if not (np.array_equal(NU[at], x) and np.array_equal(x, NU[12:36])
            and np.array_equal(e, np.arange(-28., 28.5, .5))):
        raise ValueError("Unexpected registered axes")
    if not all(s.shape == (len(x), len(e)) and np.isfinite(s).all() for s in scans.values()):
        raise ValueError("Unexpected registered profile")
    crop = abs(e) <= 24
    e = e[crop]
    op = operator(ENERGY, e, STEP, "ab")
    roots = [bank_root]
    keys = LEVELS
    if bank6 is not None:
        roots.append(bank6)
        keys += ("device6_quarter",)
    names, params, files, sources = fetch(roots)
    levels = {}
    for key in keys:
        data, verified, _, present = state_bank(files[key], at)
        levels[key] = (data.sum(axis=-2) @ op.T, data[..., 0, :] @ op.T, verified, present)
        del data

    all_present = np.logical_and.reduce([m[3] for m in levels.values()])
    use = all_present.all(axis=0)
    candidates = np.full(len(names), True)
    if use.sum() < 20:
        candidates = all_present.all(axis=1)
        use = np.full(len(x), True)
        if candidates.sum() < 43:
            raise ValueError("Inadequate common support across all levels")
    certified = np.logical_and.reduce([m[2] for m in levels.values()])[candidates][:, use]
    sources[str(profiles)] = digest(profiles)
    scans = {k: v[use][:, crop] for k, v in scans.items()}
    levels = {
        key: (cdf(full[candidates][:, use], e), cdf(f[candidates][:, use], e), ok[candidates][:, use])
        for key, (full, f, ok, _) in levels.items()
    }
    return x[use], e, scans, levels, np.array(names)[candidates], params[candidates], certified, sources


def ranking(loss, names, params, limit):
    order = np.argsort(loss, kind="stable")
    return [
        dict(model=str(names[i]), params=params[i].tolist(), loss=float(loss[i]))
        for i in order[:limit] if np.isfinite(loss[i])
    ]


def fit(bank, observation, use, e):
    return shape_loss(bank[:, use], observation[use], e)


def synthetic(cpu, level, e, params):
    ranks, errors = [], []
    for i, target in enumerate(cpu):
        loss = shape_loss(level, target, e)
        ranks.append(int(np.flatnonzero(np.argsort(loss, kind="stable") == i)[0]) + 1)
        errors.append(abs(params[np.argmin(loss)]-params[i]))
    error = np.array(errors)
    return {
        "ranks": ranks,
        "exact": ranks.count(1),
        "top5": sum(r <= 5 for r in ranks),
        "n": len(ranks),
        "marginal_exact": (error == 0.).sum(axis=0).tolist(),
        "mean_absolute_error": error.mean(axis=0).tolist(),
    }


def analyze(x, e, raw, levels, names, params, certified):
    obs = {k: cdf(v, e) for k, v in raw.items()}
    use = np.full(len(x), True)
    centers = stencil(x, use)
    cpu = levels["cpu"][0]
    repeat = {s: float(shape_loss(obs["b"], obs[s], e)) for s in ("low", "high")}
    tolerance = .5*min(repeat.values())
    shared_verified = certified.all(axis=1)
    result = {
        "repeat_w1": repeat, "repeat_tolerance": tolerance,
        "x": x.tolist(), "e": e.tolist(), "stencil_centers": x[centers].tolist(),
        "names": names.tolist(), "params": params.tolist(),
        "complete_joint_verified": int(shared_verified.sum()), "levels": {},
    }
    for level, (bank, f_bank, verified) in levels.items():
        scores = {key: fit(bank, y, use, e) for key, y in obs.items()}
        inverse = {key: ranking(loss, names, params, len(names)) for key, loss in scores.items()}
        f_inverse = {
            key: ranking(fit(f_bank, y, use, e), names, params, 10) for key, y in obs.items()
        }
        verified_inverse = {}
        if shared_verified.sum() >= 5:
            verified_inverse = {
                key: ranking(np.where(shared_verified, loss, np.inf), names, params, 10)
                for key, loss in scores.items()
            }
        verified_best = {key: int(verified[np.argmin(loss)].sum()) for key, loss in scores.items()}
        nearby = {
            key: [r for r in inverse[key] if r["loss"] <= loss.min()+tolerance]
            for key, loss in scores.items()
        }
        blocks = {}
        for center in (2, 3):
            test = abs(np.rint(x*10).astype(int)-10*center) <= 2
            train = ~test
            st = stencil(x, test)
            y = obs["low"]
            i = np.argmin(fit(bank, y, train, e))
            base = interpolate(x, y, train, x)
            blocks[str(center)] = {
                "winner": str(names[i]), "n_test": int(test.sum()),
                "verified_train": int(verified[i, train].sum()),
                "verified_test": int(verified[i, test].sum()),
                "ipt": metrics(bank[i], y, e, test, st),
                "interpolation": metrics(base, y, e, test, st),
            }
        transferred = {}
        chosen = bank[np.argmin(scores["low"])]
        mean_low = np.broadcast_to(obs["low"].mean(axis=0), obs["low"].shape)
        for key in ("high", "b", "a"):
            predictions = {"ipt": chosen, "copy_low": obs["low"], "mean_low": mean_low,
                           "mean_atlas": bank.mean(axis=0)}
            transferred[key] = {
                mode: metrics(v, obs[key], e, use, centers) for mode, v in predictions.items()
            }
        inner = use.copy()
        inner[[0, -1]] = False
        calibration = {}
        for shift in (-.1, 0., .1):
            shifted = cdf(interpolate(x, raw["b"], use, x[inner]+shift), e)
            calibration[str(shift)] = ranking(
                shape_loss(bank[:, inner], shifted, e), names, params, 10)
        result["levels"][level] = {
            "inverse": inverse, "f_only_inverse": f_inverse, "verified_inverse": verified_inverse,
            "verified_best": verified_best, "nearby": nearby,
            "block": blocks, "transfer": transferred, "calibration_b": calibration,
            "synthetic": synthetic(cpu, bank, e, params),
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--profiles", type=Path, default=Path("outputs/oh_transfer/profiles.npz"))
    p.add_argument("--bank", type=Path, default=Path("outputs/instruments"))
    p.add_argument("--bank6", type=Path, help="Optional physical-temperature 6 K comparison")
    p.add_argument("--code-revision", required=True)
    args = p.parse_args()
    x, e, raw, banks, names, params, certified, sources = load_inputs(args.profiles, args.bank, args.bank6)
    result = analyze(x, e, raw, banks, names, params, certified)
    z, response = cross(STEP, [DEVICES[key] for key in "wab"])
    j = len(z)//2
    result.update(
        fwhm_mev=float(2*np.interp(.5*response[j], response[j:][::-1], z[j:][::-1])),
        code_revision=args.code_revision,
        script_sha=digest(Path(__file__)),
        data_snapshot=data_path().name,
        sources=sources,
        seed=None,
    )
    args.out.mkdir()
    (args.out/"summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    print("Shared support:", len(names), "triples,", len(x), "fillings")
    for key, value in result["levels"].items():
        print(key, "best", {s: r[0]["params"] for s, r in value["inverse"].items()},
              "synthetic", value["synthetic"]["exact"], value["synthetic"]["top5"])


if __name__ == "__main__":
    main()
