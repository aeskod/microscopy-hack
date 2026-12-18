"""Test a common bias-dependent response from high to low on withheld hole spectra."""
import argparse
import json
import os
from pathlib import Path
import platform
import shlex
import sys

import numpy as np

from cascade_science.cause import centered, folds
from cascade_science.experiment import BIAS, NU, file_info
from cascade_science.fit import wong_on_grid


def measure(y, pred):
    e = y - pred
    return dict(rmse_ns=np.sqrt(np.mean(e**2)),
                shape_r2=1-np.sum(centered(e)**2)/np.sum(centered(y)**2))


def transfer(low, high, nu, bias, degree, background_degree):
    """Fit low = gain(V) * high + offset(V) on training fillings only."""
    gain = np.vander(bias/36, degree+1, increasing=True)
    offset = np.vander(bias/36, background_degree+1, increasing=True)
    design = np.concatenate((high[..., None] * gain,
                             np.broadcast_to(offset, (*low.shape, offset.shape[1]))), axis=-1)
    predictions = np.empty_like(low)
    checks = []
    blocks = list(folds(nu))
    for train, test in [*blocks, (nu <= -1.3, nu >= -1.)]:
        basis = design[train].reshape(-1, design.shape[-1])
        coef = np.linalg.lstsq(basis, low[train].ravel(), rcond=None)[0]
        response = gain @ coef[:degree+1]
        if np.min(response) <= 0:
            raise ValueError("Nonpositive fitted response")
        pred = design[test] @ coef
        checks.append(dict(nu_range=nu[test][[0, -1]].tolist(), gain_min=response.min(),
                           gain_max=response.max(), coef=coef.tolist(), **measure(low[test], pred)))
        if len(checks) <= len(blocks):
            predictions[test] = pred
    return dict(held_out=measure(low, predictions), folds=checks[:-1], near_zero=checks[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    root = Path(os.environ.get("CASCADE_HUNTERS_DATA", ""))
    if not root.is_absolute() or not root.is_dir() or args.run.resolve().is_relative_to(root.resolve()):
        parser.error("Provide an absolute data directory and a separate run path")
    nu = NU[NU <= -0.3]
    info, spectra = {}, {}
    for name in ("low", "high"):
        path = root / f"experiment/wong2020/fig1c_{name}_res.npz"
        info[name] = file_info(path, root)
        with np.load(path, allow_pickle=False) as data:
            spectra[name] = wong_on_grid(data, nu, BIAS)["didv"]
    if info != json.loads((args.run / "controls.json").read_text())["inputs"]:
        raise ValueError("Wong data changed")
    code = Path(__file__).resolve()
    modules = code.parents[1] / "src/cascade_science"
    paths = [code, *(modules / f"{name}.py" for name in ("experiment", "fit", "forward", "cause"))]
    report = dict(inputs=info, command=shlex.join([sys.executable, *sys.argv]),
                  platform=platform.platform(), code=[file_info(p, code.parents[1]) for p in paths])
    for d, b in [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (0, 3)]:
        key = f"gain_{d}_offset_{b}"
        result = transfer(**spectra, nu=nu, bias=BIAS, degree=d, background_degree=b)
        report[key] = result
        print(key, result["held_out"], result["near_zero"]["rmse_ns"])
    content = json.dumps(report, indent=2, allow_nan=False)
    with (args.run / "transfer.json").open("x") as out:
        out.write(content + "\n")


if __name__ == "__main__":
    main()
