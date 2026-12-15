"""The first Wong Device A experiment and its synthetic controls."""

from dataclasses import asdict, replace
from hashlib import file_digest
import platform

import numpy as np
import scipy

from .fit import (BlockReweight, Profile, affine_fit, errors, measured_normalized,
                  score_against, unit_rows, wong_on_grid)
from .forward import BOUNDS, hypotheses, load_theory, mask_18, model_normalized, render
from .overlap import compare_overlap, plot_overlap
from .pseudo import make_pseudo_trials, summarize_trials

NU = np.arange(-33, 34) / 10
BIAS = np.arange(-36.0, 37.0)


def file_info(path, root):
    with path.open("rb") as file:
        sha256 = file_digest(file, "sha256").hexdigest()
    return {"path": str(path.relative_to(root)), "sha256": sha256}


def targets(low, high, safe):
    low_sample, high_sample = (wong_on_grid(x, NU, BIAS) for x in (low, high))
    low_raw, high_raw = (x["didv"] for x in (low_sample, high_sample))
    norm_low, norm_high = (measured_normalized(x, BIAS) for x in (low_sample, high_sample))
    holes = np.broadcast_to(NU[:, None] <= -0.3, low_raw.shape)
    electrons = holes[::-1, :]
    both = np.isfinite(low_raw)
    symmetric = np.isfinite(norm_low) & np.isfinite(norm_low[::-1, ::-1])
    shared = symmetric & (np.isfinite(norm_high) | ~holes)
    return {
        "low_both": (low_raw, both),
        "low_electron": (low_raw, electrons),
        "low_hole": (low_raw, holes),
        "high_hole": (high_raw, holes),
        "low_safe18": (low_raw, both & safe),
        "low_omit18": (low_raw, both),
        "norm_low_both": (norm_low, symmetric),
        "norm_low_electron": (norm_low, electrons & shared[::-1, ::-1]),
        "norm_low_hole": (norm_low, holes & shared),
        "norm_high_hole": (norm_high, holes & shared),
    }


def block_summary(blocks, theory):
    summary = {}
    for width, block in blocks.items():
        selected = block.best.argmin(axis=0)
        values, counts = np.unique(selected, return_counts=True)
        order = np.argsort(-counts, kind="stable")
        summary[str(width / 10)] = {
            "blocks": len(block.blocks),
            "draws": int(selected.size),
            "frequency": [
                {"name": theory.points[values[i]].name, "count": int(counts[i]),
                 "frequency": float(counts[i] / selected.size)} for i in order],
            "parameter_quantiles_05_50_95": {
                parameter: np.quantile([getattr(theory.points[i], parameter) for i in selected],
                                       [0.05, 0.5, 0.95], method="nearest").tolist()
                for parameter in ("theta", "eps", "w0w1")
            }
        }
    return summary


def variants(theory, settings, scans):
    """Find each profile's winner and output a cleanly described rank table."""
    fits, ranks, maps = {}, [], {}
    half = 2 + (len(settings) - 2) // 2
    for key, scan in scans.items():
        reduced, indices = scan.best()
        less, _ = scan.best(half)
        order = np.argsort(reduced, kind="stable")
        old_order = np.argsort(less, kind="stable")
        i = int(order[0])
        use = settings[indices[i]]
        values = render(theory, NU, BIAS, use, model=i, omit_18=key == "low_omit18")[0]
        if key.startswith("norm_"):
            values = model_normalized(values, BIAS)
        valid = scan.mask
        gain, offset = affine_fit(values[valid], scan.target[valid])
        prediction = gain * values + offset
        benchmark = [j for j in order if theory.points[j].theta == 1.06]
        fits[key] = {**asdict(theory.points[i]), "nuisance": asdict(use),
                     "nuisance_index": int(indices[i]), "gain": gain, "offset": offset,
                     **errors(scan.target[valid], prediction[valid]),
                     "runner_up": theory.points[order[1]].name,
                     "runner_up_nrmse": float(np.sqrt(reduced[order[1]])),
                     "half_profile_winner": theory.points[old_order[0]].name,
                     "half_profile_top5_overlap": len(set(old_order[:5]) & set(order[:5])),
                     "full_winner_rank_on_half_design": int(np.flatnonzero(old_order == i)[0] + 1),
                     "reference_nrmse_at_full_winner": float(np.sqrt(scan.scores[0, i])),
                     "apparatus_only_best": asdict(theory.points[scan.scores[1].argmin()]),
                     "apparatus_only_best_nrmse": float(np.sqrt(scan.scores[1].min())),
                     "best_at_measured_theta": theory.points[benchmark[0]].name,
                     "nrmse_at_measured_theta": float(np.sqrt(reduced[benchmark[0]]))}
        maps[key] = (scan.target, prediction, valid)
        for rank, j in enumerate(order, 1):
            ranks.append({"fit": key, "rank": rank, **asdict(theory.points[j]),
                          "nrmse": float(np.sqrt(reduced[j])),
                          "nrmse_half": float(np.sqrt(less[j])),
                          "nuisance_index": int(indices[j]),
                          **asdict(settings[indices[j]])})
    return fits, ranks, maps


def opposite_side(fits, scans, maps):
    transfers = {}
    for prefix in ("low_", "norm_low_"):
        for source, sink in (("electron", "hole"), ("hole", "electron")):
            key, other = prefix + source, prefix + sink
            target, pred, _ = maps[key]
            mask = scans[other].mask
            gain, offset = affine_fit(pred[mask], target[mask])
            transfers[key + "_to_" + sink] = {
                "frozen": errors(target[mask], pred[mask]),
                "only_gain_offset_refit": errors(target[mask], gain * pred[mask] + offset),
                "independent_fit_nrmse": fits[other]["nrmse"],
            }
    mirror = {}
    for prefix in ("low_", "norm_low_"):
        key = prefix + "hole"
        target, _, mask = maps[key]
        reversed_y = target[::-1, ::-1][mask]
        y = target[mask]
        gain, offset = affine_fit(reversed_y, y)
        mirror[key] = {"gain": gain, "offset": offset,
                       "correlation": float(np.corrcoef(y, reversed_y)[0, 1]),
                       **errors(y, gain * reversed_y + offset)}
    return transfers, mirror


def pairs(theory, nominal_scores, profile_scores):
    """Closest distinct spectra, comparing each clean reference to another model."""
    output = []
    for kind, distances in (("nominal", nominal_scores), ("profiled", profile_scores)):
        distances = distances.copy()
        np.fill_diagonal(distances, np.inf)
        model, target = np.unravel_index(np.argsort(distances.ravel(), kind="stable"),
                                        distances.shape)
        seen = set()
        for candidate, clean in zip(model, target):
            pair = tuple(sorted((int(candidate), int(clean))))
            if pair in seen:
                continue
            seen.add(pair)
            output.append({"mode": kind, "clean": theory.points[clean].name,
                           "candidate": theory.points[candidate].name,
                           "nrmse": float(np.sqrt(distances[candidate, clean])),
                           "delta_theta": abs(theory.points[clean].theta - theory.points[candidate].theta),
                           "delta_eps": abs(theory.points[clean].eps - theory.points[candidate].eps),
                           "delta_w0w1": abs(theory.points[clean].w0w1 - theory.points[candidate].w0w1)})
            if len(seen) == 20:
                break
    return output


def residual_by_region(maps):
    result = []
    for key in ("low_both", "low_electron", "low_hole", "high_hole"):
        target, prediction, mask = maps[key]
        for lo_n, hi_n in zip((-3.4, -3, -2, -1, 0, 1, 2, 3), (-3, -2, -1, 0, 1, 2, 3, 3.4)):
            for lo_v, hi_v in zip((-37, -25, -10, 0, 10, 25), (-25, -10, 0, 10, 25, 37)):
                keep = mask & (NU[:, None] >= lo_n) & (NU[:, None] < hi_n)
                keep &= (BIAS >= lo_v) & (BIAS < hi_v)
                if keep.any():
                    local = errors(target[keep], prediction[keep])
                    result.append({"fit": key, "nu_lo": lo_n, "nu_hi": hi_n, "bias_lo": lo_v,
                                   "bias_hi": hi_v, "mean_residual_nS": local["bias"],
                                   "rmse_nS": local["rmse"], "pixels": local["pixels"]})
    return result


def stress_energy(theory, settings, scan):
    """Vary only the extra energy width beyond the main fit range."""
    baseline, indices = scan.best()
    tests = {}
    for sigma in (4.5, 6.0, 8.0):
        scores = []
        for i, profile_index in enumerate(indices):
            nuisance = replace(settings[profile_index], sigma_e_mv=sigma)
            model = render(theory, NU, BIAS, nuisance, model=i)[0]
            result = score_against(unit_rows(model[scan.mask][None, :]), scan.unit_y)[0, 0]
            scores.append(float(np.sqrt(result)))
        best = int(np.argmin(scores))
        originally_best = int(np.argmin(baseline))
        tests[str(sigma)] = {"best": asdict(theory.points[best]), "best_nrmse": scores[best],
                             "original_winner_nrmse": scores[originally_best],
                             "nrmse_by_index": scores}
    return tests


def run(root, output, power, seed, draws):
    theory = load_theory(root)
    sources, input_files = [], list(theory.files)
    base = root / "experiment" / "wong2020"
    for label in ("low", "high"):
        path = base / f"fig1c_{label}_res.npz"
        input_files.append(path)
        with np.load(path, allow_pickle=False) as handle:
            sources.append({key: handle[key] for key in ("bias", "gate", "didv", "current")})
    overlap, overlap_arrays = compare_overlap(*sources)
    plot_overlap(overlap_arrays, output / "wong_overlap.png")
    np.savez_compressed(output / "wong_overlap.npz", **overlap_arrays)

    settings = hypotheses(power, seed)
    safe = mask_18(theory, NU, BIAS, settings)
    data = targets(*sources, safe)
    scans = {key: Profile(y, mask, len(theory.points), len(settings))
             for key, (y, mask) in data.items()}
    low = scans["low_both"]
    low_hole, paired = data["low_hole"]
    high_hole, _ = data["high_hole"]
    gain, offset = affine_fit(high_hole[paired], low_hole[paired])
    overlap["fit_hole_window"] = {
        "gain": gain, "offset_nS": offset,
        "pearson_r": float(np.corrcoef(high_hole[paired], low_hole[paired])[0, 1]),
        **errors(low_hole[paired], gain * high_hole[paired] + offset),
    }
    rng = np.random.default_rng(seed + 1)
    blocks = {width: BlockReweight(low.target, low.mask, NU, width, rng, draws,
                                  len(theory.points)) for width in (4, 6)}

    reference = render(theory, NU, BIAS, settings[0])
    synthetic, trials = make_pseudo_trials(theory, NU, BIAS, reference, seed + 2)
    y_pseudo = unit_rows(synthetic.reshape(len(trials), -1))
    pseudo_profiled = np.ones((len(theory.points), len(trials)), dtype=np.float32)
    pseudo_half = pseudo_profiled.copy()
    pseudo_nominal = None
    for idx, setting in enumerate(settings):
        raw = reference if idx == 0 else render(theory, NU, BIAS, setting)
        normal = model_normalized(raw, BIAS)
        omit = render(theory, NU, BIAS, setting, omit_18=True)
        if not np.array_equal(raw[:, safe], omit[:, safe]):
            raise ValueError("The common exclusion mask allows a point to use ±1.8")
        for key, scan in scans.items():
            template = normal if key.startswith("norm_") else omit if key == "low_omit18" else raw
            scan.update(idx, template)
        for block in blocks.values():
            block.update(raw)
        delta = score_against(unit_rows(raw.reshape(len(theory.points), -1)), y_pseudo)
        if idx == 0:
            pseudo_nominal = delta
        np.minimum(pseudo_profiled, delta, out=pseudo_profiled)
        if idx < 2 + 2**(power - 1):
            np.minimum(pseudo_half, delta, out=pseudo_half)
        if idx % 64 == 0:
            print(f"Profile {idx + 1} / {len(settings)}", flush=True)

    fits, ranks, maps = variants(theory, settings, scans)
    transfers, mirror = opposite_side(fits, scans, maps)
    pseudo = {}
    per_trial = []
    common = theory.common_subgrid()
    for mode, comparison in (("nominal", pseudo_nominal), ("profiled_half", pseudo_half),
                             ("profiled", pseudo_profiled)):
        for scope, idx in (("all", None), ("balanced", common)):
            name = f"{mode}_{scope}"
            pseudo[name], rows = summarize_trials(comparison, trials, theory.points, idx)
            per_trial += [{"analysis": name, **row} for row in rows]

    clean = [j for j, trial in enumerate(trials) if trial["level"] == "clean"]
    nearest_pairs = pairs(theory, pseudo_nominal[:, clean], pseudo_profiled[:, clean])
    absent = {str(v): int((~theory.present[:, theory.nu == v]).sum())
              for v in theory.nu[theory.nu >= 0] if (~theory.present[:, theory.nu == v]).any()}
    report = {"seed": seed, "sobol_power": power, "n_profiles": len(settings),
              "versions": {"python": platform.python_version(), "numpy": np.__version__,
                           "scipy": scipy.__version__},
              "bounds": {key: bound for key, bound in zip(asdict(settings[0]), BOUNDS)},
              "instrument": {"temperature_K": 6.0, "lockin_rms_mV": 1.0,
                             "nominal_cnp_V": 0.7, "nominal_V_per_nu": 9.48},
              "theory": {"count": len(theory.points), "common_subgrid": len(common),
                         "T_K": 11.6, "xi_nm": 10, "missing_by_positive_nu": absent},
              "mask18": {"pixels_kept": int(safe.sum()), "pixels_total": int(safe.size),
                         "fraction": float(safe.mean())},
              "overlap": overlap, "fits": fits, "transfer": transfers, "measured_mirror": mirror,
              "block_reweight": block_summary(blocks, theory), "pseudo": pseudo,
              "extra_energy_blur_stress": stress_energy(theory, settings, low),
              "inputs": [file_info(path, root) for path in [*input_files, base / "meta.json"]]}
    numerics = {"nu": NU, "bias": BIAS, "safe_18": safe}
    for key, (target, prediction, mask) in maps.items():
        numerics.update({f"{key}_experiment": target, f"{key}_prediction": prediction,
                         f"{key}_residual": np.where(mask, target - prediction, np.nan),
                         f"{key}_mask": mask})
    np.savez_compressed(output / "wong_fits.npz", **numerics)
    profiles = [{"index": i, **asdict(setting)} for i, setting in enumerate(settings)]
    return (report, maps, ranks, profiles, per_trial, nearest_pairs, residual_by_region(maps))
