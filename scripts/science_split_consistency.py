"""Run the Wong Fig. 1c low side-consistency experiment on local data."""

import argparse
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import resource
import shlex
import sys
import time

import numpy as np
import scipy

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from cascade_science.experiment import BIAS, NU, file_info
from cascade_science.fit import affine_fit, wong_on_grid
from cascade_science.forward import Nuisance, hypotheses, load_theory, mask_18, render
from cascade_science.split_consistency import (JointSearch, controls, design, side_masks,
                                               simulate)

REPEATS = dict(calibrate=12, validate=8, theta=2, eps=2, ratio=2, wide=4)


def save_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def samples(theory, wong, seed):
    trials = list(design(theory.points, REPEATS))
    data = np.empty((1 + len(trials), *wong.shape))
    data[0] = wong
    rows = [{"id": 0, "level": "wong", "group": "low"}]
    reference = render(theory, NU, BIAS, Nuisance())
    for k, (level, group, rep, i, j) in enumerate(trials, 1):
        if level == "clean":
            data[k], params = reference[i], {}
        else:
            rng = np.random.default_rng([seed, k])
            data[k], params = simulate(theory, NU, BIAS, level, i, j, rng)
        rows.append({"id": k, "level": level, "group": group, "rep": rep,
                     "true_electron": i, "true_hole": j, **params})
    return data, rows


def check_real(theory, settings, masks, wong, scores):
    """Reconstruct both optima via explicit residuals in measured units."""
    fit = {}
    for key in ("common", "split"):
        profile = int(scores[key + "_profile"][0])
        result = {"profile": profile, "error": float(scores[key + "_error"][0])}
        for side, mask in zip(("electron", "hole"), masks):
            i = int(scores[key + "_" + side][0])
            x = render(theory, NU, BIAS, settings[profile], model=i)[0][mask].astype(float)
            y = wong[mask]
            gain, offset = affine_fit(x, y)
            mse = np.mean((y - (gain * x + offset))**2)
            result[side] = {**asdict(theory.points[i]), "index": i, "pixels": int(mask.sum()),
                            "gain": gain, "offset_nS": offset, "rmse_nS": float(np.sqrt(mse)),
                            "error": float(mse / y.var())}
        direct = (result["electron"]["error"] + result["hole"]["error"]) / 2
        np.testing.assert_allclose(result["error"], direct, rtol=0, atol=1e-12)
        fit[key] = result
    fit["delta"] = float(scores["delta"][0])
    return fit


def run(root, output, power, seed, sobol_seed):
    start = time.perf_counter()
    theory = load_theory(root)
    source = root / "experiment/wong2020/fig1c_low_res.npz"
    with np.load(source, allow_pickle=False) as data:
        wong = wong_on_grid(data, NU, BIAS)["didv"]
    settings = hypotheses(power, sobol_seed)
    safe = mask_18(theory, NU, BIAS, settings)
    masks = {"full": side_masks(NU, BIAS), "safe18": side_masks(NU, BIAS, safe)}
    np.savez_compressed(output / "masks.npz", nu=NU, bias=BIAS, **masks)
    save_csv(output / "models.csv", [{"index": i, **asdict(p)} for i, p in enumerate(theory.points)])
    save_csv(output / "profiles.csv", [{"index": i, **asdict(p)} for i, p in enumerate(settings)])
    maps, rows = samples(theory, wong, seed)
    save_csv(output / "trials.csv", rows)
    searches = {name: JointSearch(maps, mask) for name, mask in masks.items()}
    del maps
    print(f"{len(rows)} maps ready in {time.perf_counter()-start:.2f} s", flush=True)
    results, table = {}, []
    clean = np.arange(1, len(theory.points) + 1)
    begin = 0
    for limit in (2 + 2**(power-1), len(settings)):
        for k in range(begin, limit, 4):
            batch = []
            for setting in settings[k:min(k+4, limit)]:
                raw = render(theory, NU, BIAS, setting)
                omit = render(theory, NU, BIAS, setting, omit_18=True)
                np.testing.assert_array_equal(raw[:, safe], omit[:, safe])
                batch.append(raw)
            templates = np.stack(batch)
            for search in searches.values():
                search.update(templates)
            if (k - begin) % 64 == 0:
                print(f"{search.count} profiles, {time.perf_counter()-start:.2f} s", flush=True)
        begin = limit
        for name, search in searches.items():
            tag = f"{name}_{limit}"
            scores = search.snapshot()
            np.testing.assert_array_equal(scores["common_electron"][clean], clean - 1)
            np.testing.assert_allclose(scores["common_error"][clean], 0, atol=1e-12)
            save_csv(output / f"{tag}.csv", [
                {"id": i, **{k: v[i] for k, v in scores.items()}} for i in range(len(rows))])
            fit = check_real(theory, settings, masks[name], wong, scores)
            checks = controls(scores, rows)
            results[tag] = {"wong": fit, "controls": checks,
                            "max_clean_error": float(scores["common_error"][clean].max())}
            for level, stats in checks.items():
                for group, values in stats["groups"].items():
                    table.append({"mask": name, "profiles": limit, "level": level, "group": group,
                                  "wong_common": fit["common"]["error"],
                                  "wong_split": fit["split"]["error"], "wong_delta": fit["delta"],
                                  "threshold": stats["threshold"], **values})
    save_csv(output / "comparison.csv", table)
    files = [PROJECT / "src/cascade_science" / (stem + ".py")
             for stem in ("__init__", "forward", "fit", "experiment", "pseudo", "overlap",
                          "split_consistency")]
    cpu = Path("/proc/cpuinfo")
    model = next((line.split(":", 1)[1].strip() for line in cpu.read_text().splitlines()
                  if line.startswith("model name")), "") if cpu.exists() else platform.processor()
    summary = {
        "command": shlex.join([sys.executable, *sys.argv]),
        "seed": seed, "sobol_seed": sobol_seed, "power": power, "repeats": REPEATS,
        "platform": platform.platform(), "cpu": model,
        "environment": {k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                  "MKL_NUM_THREADS", "CASCADE_HUNTERS_DATA")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__},
        "inputs": [file_info(path, root) for path in (*theory.files, source)],
        "code": [file_info(path, PROJECT) for path in files + [Path(__file__).resolve()]],
        "seconds": time.perf_counter() - start,
        "peak_rss_MiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                        (1024**2 if sys.platform == "darwin" else 1024),
        "results": results,
    }
    with (output / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    print(output, summary["seconds"], summary["peak_rss_MiB"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--power", type=int, choices=range(3, 13), default=9)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--sobol-seed", type=int, default=20261215)
    args = parser.parse_args()
    root = Path(os.environ.get("CASCADE_HUNTERS_DATA", ""))
    output = args.output.resolve()
    if not root.is_absolute() or not root.is_dir() or output.is_relative_to(root.resolve()):
        parser.error("Provide an absolute local CASCADE_HUNTERS_DATA and a separate output path")
    if min(args.seed, args.sobol_seed) < 0:
        parser.error("Seeds must be nonnegative")
    output.mkdir(parents=True, exist_ok=False)
    run(root.resolve(), output, args.power, args.seed, args.sobol_seed)
