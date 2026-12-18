"""Read-only audit of the archived IPT grid comparison, independent of its main runner."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.distance import cdist

from cascade_science.cascade_signal import describe, events


BANK = Path("outputs/instruments")
RESULTS = Path("outputs/impact_all")
PAIRS = (("hybrid", "half"), ("quarter", "eighth"), ("eighth", "narrow"))
FWHM = 4.036490689932768


def rows(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def read_state(level, name, width=36):
    with np.load(BANK/level/(name+".npz"), allow_pickle=False) as state:
        use = abs(state["w"]) <= width
        return (state["w"][use], state["p116"][:, 0, use], state["present"],
                state["verified"], state["margin"])


def integrate(w, spectra):
    # Integral of the piecewise-linear density at 1/32 meV spacing.
    fine = np.linspace(w[0], w[-1], 8*(len(w)-1)+1)
    y = np.array([np.interp(fine, w, p) for p in spectra])
    cumulative = cumulative_trapezoid(y, fine, axis=-1, initial=0.)
    area = cumulative[:, -1]
    return fine, cumulative/area[:, None], area


def quantile(x, cdf, probabilities):
    return np.array([np.interp(probabilities, f, x) for f in cdf])


def synthetic():
    x = np.arange(-144, 145)/4
    nu = np.arange(39)/10
    single = np.exp(-.5*((x - 4.*np.tanh((nu[:, None]-1.75)/.035))/1.65)**2)
    amplitude = np.exp(-.5*(x/1.65)**2)*(1+3*(nu[:, None] > 1.75))
    output = {}
    for name, line in (("smooth_single_peak", single), ("amplitude_step", amplitude)):
        f = describe(x, line)
        hit, _ = events(f, np.ones(len(nu), bool), "edge", FWHM/2)
        output[name] = dict(steps=np.flatnonzero(hit).tolist(), max_score=float(np.nanmax(f.excess)),
                            area_ratio=float(f.area[-1]/f.area[0]))
    return output


def event_audit():
    output = []
    for row in rows(RESULTS/"events.csv"):
        pair = row["left"], row["right"]
        if (pair not in PAIRS or row["tolerance"] != "0.1" or
                row["setting"] not in ("primary", "inner", "outer", "mix", "cold")):
            continue
        keys = ("setting", "kind", "mask", "cutoff", "windows", "full", "same_number",
                "stable", "before", "after", "matches", "moved")
        output.append(dict(pair=pair, **{key: row[key] for key in keys}))
    return output


def worst_widths():
    worst = {}
    for row in rows(RESULTS/"states.csv"):
        key = row["left"], row["right"]
        if key in PAIRS and row["setting"] == "primary" and row["verified"] == "True":
            if key not in worst or float(row["width"]) > float(worst[key]["width"]):
                worst[key] = row
    output = []
    for pair, row in worst.items():
        index = round(10*float(row["nu"]))
        values = {}
        for width in (28, 36, 48):
            values[width] = []
            for level in pair:
                w, spectrum, *_ = read_state(level, row["model"], width)
                x, f, mass = integrate(w, spectrum[index:index+1])
                q = quantile(x, f, [.1, .9])[0]
                values[width].append(dict(width=float(q[1]-q[0]), mass=float(mass[0]),
                                          q10=float(q[0]), q90=float(q[1]),
                                          peak=float(w[np.argmax(spectrum[index])])))
        output.append(dict(pair=pair, state=row["model"], nu=row["nu"],
                           margins=[row["margin_a"], row["margin_b"]], reported=row["width"],
                           values=values))
    return output


def ranking(names):
    output = []
    for pair in PAIRS:
        profiles, states, maps = [], [], []
        probabilities = (np.arange(129)+.5)/129
        for level in pair:
            q, present, verified, margins, spectra = [], [], [], [], []
            for name in names:
                w, s, p, ok, margin = read_state(level, name)
                x, f, _ = integrate(w, s)
                q.append(quantile(x, f, probabilities))
                present.append(p)
                verified.append(ok)
                margins.append(margin)
                spectra.append(s)
            profiles.append(np.stack(q))
            states.append(tuple(map(np.stack, (present, verified, margins))))
            maps.append(describe(w, np.stack(spectra)))
        present = states[0][0] & states[1][0]
        verified = states[0][1] & states[1][1]
        physical_margin = (states[0][2] >= -1.e-5) & (states[1][2] >= -1.e-5)
        review = dict(pair=pair, present_columns=np.flatnonzero(present.all(axis=0)).tolist(),
                      common_verified_columns=np.flatnonzero(verified.all(axis=0)).tolist(),
                      physical_margin_failed=int((verified & ~physical_margin).sum()),
                      n_verified=int(verified.sum()))
        for kind, cutoff in (("edge", FWHM/2), ("center", .025)):
            a, good = events(maps[0], verified & physical_margin, kind, cutoff)
            b, _ = events(maps[1], verified & physical_margin, kind, cutoff)
            review[f"margin_{kind}"] = dict(
                windows=int(good.sum()), full=int(good[:, 2:-2].all(axis=1).sum()),
                with_window=int(good.any(axis=1).sum()), events=[int(a.sum()), int(b.sum())],
                exact_concordance=int((a == b).all(axis=1)[good.any(axis=1)].sum()))
        for label, mask in (("present", present), ("verified", verified)):
            use = np.flatnonzero(mask.all(axis=0))
            if not len(use):
                continue
            a, b = (z[:, use, :].reshape(len(names), -1) for z in profiles)
            costs = cdist(a, b, metric="cityblock")/a.shape[-1]
            for forward, d in ((True, costs), (False, costs.T)):
                order = np.argsort(d, axis=1)
                bad = [(names[i], names[j]) for i, j in enumerate(order[:, 0]) if i != j]
                review[f"{label}_{'forward' if forward else 'reverse'}"] = dict(
                    switched=bad, min_runner_gap=float(np.min(np.diff(np.sort(d, axis=1)[:, :2], axis=1))))
        output.append(review)
    return output


def rerun_changed_ranks():
    output = []
    for r in rows(RESULTS/"recovery.csv"):
        pair = r["left"], r["right"]
        if (r["setting"], r["delta"], r["exact"]) != ("primary", "True", "False") or not (
                pair in PAIRS or pair[::-1] in PAIRS):
            continue
        model, winner = r["model"], r["winner"]
        cdfs, masks = [], []
        for level, name in ((pair[0], model), (pair[1], model), (pair[1], winner)):
            w, s, _, verified, _ = read_state(level, name)
            x, f, _ = integrate(w, s)
            cdfs.append(np.diff(f, axis=0))
            masks.append(verified[1:] & verified[:-1])
        both = np.logical_and.reduce(masks)
        mismatch = np.array([np.trapezoid(abs(cdfs[0]-f), x, axis=-1) for f in cdfs[1:]])
        truth = masks[0] & masks[1]
        output.append(dict(pair=pair, model=model, winner=winner, d_all=mismatch.mean(axis=1).tolist(),
                           verified=int(both.sum()), d_verified=mismatch[:, both].mean(axis=1).tolist(),
                           truth_support=int(truth.sum()), true_sum=float(mismatch[0, truth].sum()),
                           winner_lower_bound=float(mismatch[1, both].sum()),
                           winner_missing=int((truth & ~masks[2]).sum()),
                           reported_disproved=r["disproved"]))
    return output


def main():
    temperatures = {}
    for r in rows(BANK/"records.csv"):
        temperatures.setdefault(r["level"], set()).add(float(r["T"]))
    names = [r["name"] for r in rows(BANK/"models.csv")]
    report = dict(temperatures={k: sorted(v) for k, v in temperatures.items()}, synthetic=synthetic(),
                  events=event_audit(), worst_widths=worst_widths(), ranking=ranking(names),
                  changed_ranks=rerun_changed_ranks())
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
