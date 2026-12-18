"""Wong Device A: channel consistency, smooth trends and finer spectral structure."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shlex
import sys

import numpy as np

from cascade_science.cause import centered, folds, outer_slope, summarize
from cascade_science.channel_check import run_channels
from cascade_science.experiment import NU, BIAS
from cascade_science.fit import wong_on_grid
from cascade_science.forward import hypotheses, load_theory, render


def trend_controls(y, proxy):
    """Give gate alone the same number of coefficients as quadratic + current."""
    out = {}
    for degree in (2, 3, 4):
        for extra in (False, True):
            design = np.vander(NU, degree + 1)
            if extra:
                design = np.column_stack([design, proxy])
            prediction = np.empty_like(y)
            errors = []
            for train, test in folds(NU):
                coef = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
                prediction[test] = design[test] @ coef
                errors.append(float(np.sqrt(np.mean((prediction[test] - y[test])**2))))
            key = f"degree_{degree}" + ("_pos" if extra else "")
            out[key] = dict(fold_rmse=errors, **summarize(y, prediction, NU, BIAS))
    return out


def unit_maps(x):
    flat = x.reshape(-1, x.shape[-2]*x.shape[-1])
    scale = np.linalg.norm(flat, axis=1, keepdims=True)
    return np.divide(flat, scale, out=np.zeros_like(flat), where=scale > 0)


def compare_structure(low, high, nu, theory, settings):
    """Profile one positive scale after removing the same trends in all three maps."""
    projectors, result, targets = {}, {}, {}
    for degree in (1, 2, 3):
        basis = np.vander(nu, degree + 1)
        proj = np.eye(len(nu)) - basis @ np.linalg.pinv(basis)
        projectors[degree] = proj
        observed = proj @ centered(low)
        targets[degree] = unit_maps(np.stack((observed, proj @ centered(high))))
        a, b = targets[degree]
        result[degree] = dict(low_rms_ns=np.sqrt(np.mean(observed**2)),
                              remaining_fraction=np.sum(observed**2)/np.sum(centered(low)**2),
                              low_high_r=float(a @ b), best_low_r=-np.inf)
    for j, nuisance in enumerate(settings):
        batch = centered(render(theory, nu, BIAS, nuisance).astype(float))
        for degree, proj in projectors.items():
            correlations = unit_maps(proj @ batch) @ targets[degree].T
            i = int(correlations[:, 0].argmax())
            if correlations[i, 0] > result[degree]["best_low_r"]:
                result[degree].update(best_low_r=correlations[i, 0], profile=j,
                                      model=theory.points[i].name, same_template_high_r=correlations[i, 1])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    root = Path(os.environ.get("CASCADE_HUNTERS_DATA", ""))
    if not root.is_absolute() or not root.is_dir() or args.run.resolve().is_relative_to(root.resolve()):
        parser.error("Provide an absolute data directory and a separate run path")
    main_report = json.loads((args.run / "summary.json").read_text())
    source = Path(__file__).resolve().parents[1] / "src/cascade_science"
    paths = [Path(__file__), *(source / f"{module}.py" for module in
                              ("cause", "channel_check", "experiment", "fit", "forward", "overlap"))]
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in paths}
    for name, digest in main_report["source_sha256"].items():
        if name in hashes and hashes[name] != digest:
            raise ValueError(f"Source changed: {name}")
    for name, digest in main_report["data_sha256"].items():
        if sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Data changed: {name}")

    report = run_channels(root)
    wong = root / "experiment/wong2020"
    v = np.arange(-70., 71.)
    hole = NU <= -0.3
    with np.load(wong / "fig1c_low_res.npz", allow_pickle=False) as src:
        low = wong_on_grid(src, NU, v)
    with np.load(wong / "fig1c_high_res.npz", allow_pickle=False) as src:
        high = wong_on_grid(src, NU[hole], BIAS)["didv"]
    y = low["didv"][:, abs(v) <= 36]
    proxy = outer_slope(low["current"], v, 45, 70)
    trend = trend_controls(y, proxy)
    for method, base in (("degree_2", "gate2"), ("degree_2_pos", "gate2_pos")):
        np.testing.assert_allclose(trend[method]["rmse"], main_report["held_out"][base]["rmse"])
    settings = hypotheses((main_report["profiles"] - 2).bit_length() - 1, main_report["seed"])
    if len(settings) != main_report["profiles"]:
        raise ValueError("Unexpected profile count")
    structure = compare_structure(y[hole], high, NU[hole], load_theory(root, energy_limit=140), settings)
    report.update(command=shlex.join([sys.executable, *sys.argv]), platform=platform.platform(),
                  source_sha256=hashes, seed=main_report["seed"], profiles=len(settings),
                  trends=trend, fine_structure=structure)
    content = json.dumps(report, indent=2, allow_nan=False)
    with (args.run / "controls.json").open("x") as handle:
        handle.write(content + "\n")
    print(structure)


if __name__ == "__main__":
    main()
