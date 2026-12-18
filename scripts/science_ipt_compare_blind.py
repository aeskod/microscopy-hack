"""Read-only audit of saved IPT states on the official nonnegative filling mask."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import shlex
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"
if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})

import numpy as np
import scipy
from scipy.fft import next_fast_len
from scipy.signal import hilbert


LEVELS = {
    "hybrid": (.25, .25), "half": (.125, .25), "quarter": (.0625, .25),
    "eighth": (.03125, .25), "reduced": (.03125, .125),
    "sixteenth": (.015625, .125), "narrow": (.015625, .0625),
}
CPU_FOLDERS = [f"cpu{i}" for i in range(5)]
GPU_FOLDERS = ["cuda", "cuda2"]
KB = 0.08617333262
N = 8
GAMMA_C = 1.
CHARGE_TOL = 1e-4
PAIR_TOL = 1e-6
SPECTRAL_TOL = .05
TRAPZ = getattr(np, "trapezoid", None) or np.trapz


def read(path, hashes):
    data = path.read_bytes()
    hashes[str(path)] = sha256(data).hexdigest()
    return np.load(BytesIO(data), allow_pickle=False)


def filling(value, atol=1e-7):
    value = float(value)
    tick = round(value * 10)
    if not np.isfinite(value) or abs(value - tick / 10) > atol:
        raise ValueError(f"Unexpected target filling {value}")
    return tick


def check_grid(w, dw):
    if w.ndim != 1 or w[0] != -300. or w[-1] != 300. or np.any(np.diff(w) != dw):
        raise ValueError(f"Unexpected frequency grid: {w.shape}, {w[0]}, {w[-1]}, {dw}")


def pair_bounds(n):
    m = N * np.clip(n, 0., 1.)
    k = np.floor(m)
    return (k * (k - 1.) + 2. * k * (m - k)) / (N * (N - 1)), n


def checks():
    # Enumerate all 28 two-charge mixtures and the singleton at each integer.
    for m in np.linspace(0., 8., 81):
        options = [i * (i - 1) for i in range(9) if i == m]
        options += [((j - m) * i * (i - 1) + (m - i) * j * (j - 1)) / (j - i)
                    for i in range(9) for j in range(i + 1, 9) if i < m < j]
        np.testing.assert_allclose(np.array(pair_bounds(m / 8)) * 56,
                                   [min(options), max(options)], rtol=0, atol=1e-14)
    w = np.linspace(-300., 300., 2401)
    g = 1. / (w + 2j)
    estimate = reconstruct(np.array([g.imag]))[0]
    np.testing.assert_allclose(estimate[abs(w) <= 10], g.real[abs(w) <= 10], rtol=0, atol=5e-6)
    np.testing.assert_allclose(distances([w, -w], [w, -w], w), (0., 0., 0.), atol=0)
    np.testing.assert_allclose(distances([2*w, -w], [w, -w], w)[:2], (.5, 1.), atol=0)


def reconstruct(imag):
    """Finite-window Kramers–Kronig estimate, with zero-padding outside the input."""
    pad = imag.shape[-1]
    total = next_fast_len(5 * pad)
    padded = np.pad(imag, ((0, 0), (2 * pad, total - 3 * pad)))
    return -hilbert(padded, axis=-1).imag[:, 2 * pad:3 * pad]


def quantile(values):
    if not len(values):
        return None
    return dict(zip(("median", "p95", "maximum"), map(float, np.percentile(values, [50, 95, 100])),
                    strict=True))


def diagnostics(w, af, ac, sig, dm, u, temperature, targets, gf):
    """Independent quadratures on the saved arrays, without replay or reported flags."""
    if not all(np.isfinite(x).all() for x in (af, ac, sig, dm, gf)):
        raise ValueError("Nonfinite primary arrays")
    dw = w[1] - w[0]
    fw = (1. - np.tanh(w / (2. * KB * temperature))) / 2.
    total = (af + ac) * fw
    q = 2. * dw * total.sum(axis=-1) + 16. * GAMMA_C / (np.pi * -w[0]) - 12.
    q_trap = q - dw * (total[..., 0] + total[..., -1])
    diag = np.diagonal(dm, axis1=-2, axis2=-1).real
    q_dm = 2. * (np.sum(diag, axis=-1) - 6.)
    n = (af * fw).sum(axis=-1) * dw / 4.
    n_trap = TRAPZ(af * fw, w, axis=-1) / 4.
    n_dm = diag[..., 8:].mean(axis=-1)
    correction = TRAPZ((sig * gf).imag * fw, w, axis=-1) / (np.pi * u * (N - 1))
    rect_correction = (dw * ((sig * gf).imag * fw).sum(axis=-1)
                       / (np.pi * u * (N - 1)))
    d = n ** 2 - correction
    d_trap = n_trap ** 2 - correction
    d_dm = n_dm ** 2 - correction
    d_rect = n ** 2 - rect_correction
    lo, hi = pair_bounds(n)
    lo_trap, _ = pair_bounds(n_trap)
    lo_dm, _ = pair_bounds(n_dm)
    min_spectral = np.minimum(af.min(axis=-1), ac.min(axis=-1))
    result = {
        "q": q, "abs_charge": abs(q - targets), "abs_charge_trap": abs(q_trap - targets),
        "abs_charge_dm": abs(q_dm - targets), "abs_dm_minus_spectral": abs(q_dm - q),
        "n": n, "n_trap": n_trap, "n_dm": n_dm, "d": d, "dmin": lo, "dmax": hi,
        "d_gap": d - lo, "d_upper_gap": hi - d,
        "d_gap_trap": d_trap - lo_trap, "d_gap_dm": d_dm - lo_dm,
        "d_gap_rect": d_rect - lo, "min_spectral": min_spectral,
        "charge_ok": abs(q - targets) <= CHARGE_TOL,
        "pair_low": d < lo - PAIR_TOL, "pair_high": d > hi + PAIR_TOL,
        "pair_low_robust": (np.maximum.reduce([d - lo, d_trap - lo_trap, d_dm - lo_dm, d_rect - lo])
                            < -PAIR_TOL),
        "n_outside": (n < -PAIR_TOL) | (n > 1. + PAIR_TOL),
        "negative_spectral": min_spectral < -1e-10,
        "f_mass": TRAPZ(af, w, axis=-1) / 4.,
        "c_mass": TRAPZ(ac, w, axis=-1) / 8.,
    }
    return result


def row_at(metrics, index):
    return {key: np.asarray(value)[index].item() for key, value in metrics.items()}


def distances(a, b, grid):
    a, b = np.asarray(a), np.asarray(b)
    squared = TRAPZ((a - b) ** 2, grid, axis=-1)
    norms_a = TRAPZ(a ** 2, grid, axis=-1)
    norms_b = TRAPZ(b ** 2, grid, axis=-1)
    if min(norms_a.min(), norms_b.min()) <= 0:
        raise ValueError("Zero spectral normalization")
    return tuple(float(np.sqrt(squared / den).max())
                 for den in (norms_a, norms_b, (norms_a + norms_b) / 2))


def on_grid(spectra, source, dest):
    if dest[0] < source[0] or dest[-1] > source[-1]:
        raise ValueError("Unsupported extrapolation")
    if np.array_equal(source, dest):
        return spectra
    return tuple(np.interp(dest, source, channel) for channel in spectra)


def official(path, hashes):
    with read(path, hashes) as z:
        u = float(json.loads(str(z["params_json"]))["thf"]["U"])
        temperature = float(z["T_K"])
        w = z["w"]
        keep = z["nu"] >= 0.
        # The published labels contain the achieved charge, near the nominal 0.1 grid.
        ticks = [filling(t, atol=1e-3) for t in z["nu"][keep]]
        af, ac = z["A_f"][keep].astype(float), z["A_c"][keep].astype(float)
    if len(set(ticks)) != len(ticks) or not np.all(np.diff(w) > 0):
        raise ValueError(f"Invalid official mask or grid: {path}")
    return w, dict(zip(ticks, zip(af, ac, strict=True), strict=True)), u, temperature


def full(path, hashes, tick, temperature, u):
    with read(path, hashes) as z:
        w, g, gf, sig, dm = (z[key] for key in ("w", "Gloc", "Gf", "sig", "dm"))
        check_grid(w, .25)
        if (float(z["U"]) != u or float(z["T"]) != temperature or float(z["gamma_c"]) != GAMMA_C
                or set(z["terms"]) != {"lmf"} or float(z["eta"]) != .25
                or int(z["sample_len"]) != 6 or float(z["eta_s"]) != 0.):
            raise ValueError(f"Unexpected matching parameters: {path}")
        if g.shape != (len(w), 12) or gf.shape != w.shape or dm.shape != (12, 12):
            raise ValueError(f"Bad full array shape: {path}")
        np.testing.assert_allclose(gf, g[:, 8:].mean(axis=1), atol=2e-11, rtol=2e-11)
        af, ac = -g[:, 8:].imag.sum(axis=1) / np.pi, -g[:, :8].imag.sum(axis=1) / np.pi
        data = diagnostics(w, af, ac, sig, dm, u, temperature, tick / 10, gf)
        result = {key: np.asarray(value).item() for key, value in data.items()}
        result["abs_q_minus_saved"] = abs(result["q"] - float(z["nu"]))
        result["abs_n_dm_minus_saved"] = abs(result["n_dm"] - float(z["nf"]))
        result["attempt"] = str(z["attempt"]) if "attempt" in z else ""
    kk = reconstruct(gf.imag[None, :])[0] + 1j * gf.imag
    shift = TRAPZ(((sig * gf).imag - (sig * kk).imag) *
                  (1. - np.tanh(w / (2. * KB * temperature))) / 2., w) / (np.pi * u * (N - 1))
    result["kk_gap_shift"] = float(shift)
    return w, (af, ac), result


def compact(path, hashes, temperature, u, step, official_mask):
    with read(path, hashes) as z:
        w, af, ac, sig, dm = [z[key] for key in ("w", "af", "ac", "sigma", "dm")]
        ticks = [filling(value) for value in z["nu"]]
    check_grid(w, step)
    if (len(set(ticks)) != len(ticks) or af.shape != (len(ticks), len(w))
            or ac.shape != af.shape or sig.shape != af.shape or dm.shape != (len(ticks), 12, 12)):
        raise ValueError(f"Invalid compact arrays: {path}")
    keep = [(i, k) for i, k in enumerate(ticks) if k in official_mask]
    if not keep:
        return w, {}, {}
    indices, ticks = zip(*keep, strict=True)
    af, ac, sig, dm = (array[list(indices)] for array in (af, ac, sig, dm))
    imag = -np.pi * af / 4.
    gf = reconstruct(imag) + 1j * imag
    data = diagnostics(w, af, ac, sig, dm, u, temperature, np.asarray(ticks) / 10., gf)
    return (w, dict(zip(ticks, zip(af, ac, strict=True), strict=True)),
            {tick: row_at(data, i) for i, tick in enumerate(ticks)})


def save_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, obj):
    with path.open("x") as file:
        json.dump(obj, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def add_distances(rows, model, tick, kind, wa, a, wb, b):
    def eval_pair(grid):
        return distances(on_grid(a, wa, grid), on_grid(b, wb, grid), grid)

    fine = wa if len(wa) > len(wb) and not kind.endswith("/official") else wb
    coarse = wa if len(wa) < len(wb) else wb
    rel_a, rel_b, rel_sym = eval_pair(fine)
    entry = dict(model=model, tick=tick, comparison=kind, rel_a=rel_a, rel_b=rel_b,
                 rel_sym=rel_sym, rel_sym_coarse=eval_pair(coarse)[2])
    rows.append(entry)


def exact_pass(files, outputs, hashes):
    results, comparisons, overlaps, mask = [], [], [], []
    for f in files:
        wo, ref, u, temp = official(f, hashes)
        for tick, published in ref.items():
            mask.append((f.stem, tick))
            name = f"nu_{tick / 10:+.2f}.npz"
            paths = {engine: [outputs / part / f.stem / subdir / name for part in parts]
                     for engine, parts, subdir in (("cpu", CPU_FOLDERS, "cpu"),
                                                    ("fp64", GPU_FOLDERS, "fp64"))}
            main = {}
            for engine, candidates in paths.items():
                existing = [p for p in candidates if p.is_file()]
                if not existing:
                    continue
                if engine == "cpu" and len(existing) != 1:
                    raise ValueError(f"Ambiguous CPU input {existing}")
                # Keep the original CUDA where present and independently check every overlap.
                selected = existing[0]
                w, a, row = full(selected, hashes, tick, temp, u)
                main[engine] = w, a
                results.append(dict(model=f.stem, tick=tick, engine=engine, file=str(selected), **row))
                add_distances(comparisons, f.stem, tick, f"{engine}/official", w, a, wo, published)
                if len(existing) > 1:
                    w2, a2, row2 = full(existing[1], hashes, tick, temp, u)
                    add_distances(comparisons, f.stem, tick, "cuda/cuda2", w, a, w2, a2)
                    overlaps.append(dict(model=f.stem, tick=tick, same_bytes=hashes[str(selected)] ==
                                         hashes[str(existing[1])], **row2))
            if "cpu" in main and "fp64" in main:
                w, a = main["cpu"]
                w2, a2 = main["fp64"]
                add_distances(comparisons, f.stem, tick, "cpu/fp64", w, a, w2, a2)
    return results, comparisons, overlaps, mask


def compact_pass(files, outputs, hashes):
    results, comparisons = [], []
    for f in files:
        wo, ref, u, temp = official(f, hashes)
        prior_level = None
        by_level = {}
        for level, (step, eta) in LEVELS.items():
            path = outputs / f"sampling_{level}" / f.stem / "states.npz"
            if not path.is_file():
                continue
            w, spectra, metrics = compact(path, hashes, temp, u, step, ref)
            by_level[level] = (w, spectra)
            previous = by_level.get(prior_level)
            for tick, a in spectra.items():
                results.append(dict(model=f.stem, tick=tick, engine=level, file=str(path),
                                    step=step, eta=eta, **metrics[tick]))
                add_distances(comparisons, f.stem, tick, f"{level}/official", w, a, wo, ref[tick])
                if previous and tick in previous[1]:
                    old_w, old_spectra = previous
                    add_distances(comparisons, f.stem, tick, f"{prior_level}/{level}",
                                  old_w, old_spectra[tick], w, a)
                if level == "hybrid":
                    name = f"nu_{tick / 10:+.2f}.npz"
                    candidates = [outputs / folder / f.stem / "fp64" / name for folder in GPU_FOLDERS]
                    file = next((p for p in candidates if p.is_file()), None)
                    if file:
                        with read(file, hashes) as z:
                            old_w, g = z["w"], z["Gloc"]
                        b = (-g[:, 8:].imag.sum(axis=1) / np.pi, -g[:, :8].imag.sum(axis=1) / np.pi)
                        add_distances(comparisons, f.stem, tick, "fp64/hybrid", old_w, b, w, a)
            prior_level = level
            if len(by_level) > 2:
                del by_level[next(iter(by_level))]
    return results, comparisons


def physically_ok(row):
    return row["charge_ok"] and all(not row[key] for key in (
        "pair_low", "pair_high", "n_outside", "negative_spectral"))


def result_stats(rows):
    stats = {k: sum(r[k] for r in rows) for k in (
        "charge_ok", "pair_low", "pair_low_robust", "pair_high", "n_outside", "negative_spectral")}
    stats.update(saved=len(rows), maps=len({r["model"] for r in rows}),
                 charge_and_pair=sum(physically_ok(r) for r in rows),
                 charged_pair_low=sum(r["charge_ok"] and r["pair_low"] for r in rows),
                 charged_pair_low_robust=sum(r["charge_ok"] and r["pair_low_robust"] for r in rows),
                 most_negative_gap=min((r["d_gap"] for r in rows), default=None))
    for k in ("abs_charge", "abs_charge_trap", "abs_charge_dm", "abs_dm_minus_spectral",
              "abs_q_minus_saved", "abs_n_dm_minus_saved"):
        stats[k] = quantile([r[k] for r in rows if k in r])
    if rows and "kk_gap_shift" in rows[0]:
        stats["kk_shift_abs"] = quantile([abs(r["kk_gap_shift"]) for r in rows])
        stats["kk_class_changes"] = sum(r["pair_low"] != (r["d_gap"] + r["kk_gap_shift"] < -PAIR_TOL)
                                        for r in rows)
    return stats


def stratified(mask, rows, spectra):
    by_engine = {key: [r for r in rows if r["engine"] == key] for key in
                 dict.fromkeys(r["engine"] for r in rows)}
    by_comparison = {key: [r for r in spectra if r["comparison"] == key] for key in
                     dict.fromkeys(r["comparison"] for r in spectra)}

    def scope(mask):
        wanted = set(mask)
        engines = {k: [r for r in group if (r["model"], r["tick"]) in wanted]
                   for k, group in by_engine.items()}
        comparisons = {k: [r for r in group if (r["model"], r["tick"]) in wanted]
                       for k, group in by_comparison.items()}
        physical = None
        if {"cpu", "fp64"} <= engines.keys():
            pairs = [{(r["model"], r["tick"]): r for r in engines[k]} for k in ("cpu", "fp64")]
            keys = pairs[0].keys() & pairs[1].keys()
            physical = Counter()
            for key in keys:
                a, b = (physically_ok(series[key]) for series in pairs)
                physical["both" if a and b else "cpu_only" if a else "fp64_only" if b else "neither"] += 1
        return {
            "official": len(wanted),
            "engines": {k: result_stats(group) for k, group in engines.items()},
            "physical_pair": physical,
            "comparisons": {k: {"paired": len(group), **{
                field: {"within": sum(r[field] <= SPECTRAL_TOL for r in group),
                        "quantiles": quantile([r[field] for r in group])}
                for field in ("rel_a", "rel_b", "rel_sym", "rel_sym_coarse")}}
                for k, group in comparisons.items()},
        }

    bins = [(0, 0), (1, 9), (10, 19), (20, 29), (30, 39), (40, 40)]
    return {"overall": scope(mask), "filling_bins": {
        f"{a / 10:.1f}–{b / 10:.1f}": scope([x for x in mask if a <= x[1] <= b]) for a, b in bins}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--phase", required=True, choices=("exact", "sampling"))
    args = ap.parse_args()
    outputs = Path("outputs")
    if args.out.parent != outputs or not args.out.name.startswith("compare_blind"):
        ap.error("Use a new outputs/compare_blind* directory")
    checks()
    files = sorted((Path(os.environ["CASCADE_HUNTERS_DATA"]) / "theory/ipt").glob("*.npz"))
    if len(files) != 86:
        raise ValueError(f"Expected 86 official maps, found {len(files)}")
    args.out.mkdir()
    hashes = {}
    model = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                  if s.startswith("model name")), None)
    metadata = dict(revision=os.environ["STUDY_REVISION"], command=shlex.join(["python", *sys.argv]),
                    script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), data=str(files[0].parent),
                    data_revision="ef23a5e19f3c90fa8114f0d4e3abea8d5b35e693",
                    platform=platform.platform(), cpu=model, affinity=sorted(os.sched_getaffinity(0)),
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    seed=None, charge_tolerance=CHARGE_TOL, pair_tolerance=PAIR_TOL,
                    spectral_tolerance=SPECTRAL_TOL, models=len(files), sampling_levels=LEVELS)
    save_json(args.out / "run.json", metadata)
    if args.phase == "exact":
        result, spectra, overlaps, mask = exact_pass(files, outputs, hashes)
        save_csv(args.out / "cuda_overlaps.csv", overlaps)
    else:
        mask = [(f.stem, tick) for f in files for tick in official(f, hashes)[1]]
        result, spectra = compact_pass(files, outputs, hashes)
    save_csv(args.out / "states.csv", result)
    save_csv(args.out / "spectra.csv", spectra)
    save_json(args.out / "summary.json", stratified(mask, result, spectra))
    save_json(args.out / "input_sha256.json", hashes)
    print(f"{args.out}: {len(mask)} masked targets, {len(result)} states, {len(spectra)} spectral comparisons")


if __name__ == "__main__":
    main()
