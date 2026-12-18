"""Probe mirror symmetry directly between measured Wong spectra, without IPT."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shlex
import sys

import numpy as np

from cascade_science.cause import centered, oracle_fit
from cascade_science.experiment import BIAS, NU, file_info
from cascade_science.fit import wong_on_grid
from cascade_science.forward import V_PER_NU


def reflected(source, nu, bias, gate_offset, bias_offset):
    """Reflect in raw gate and bias coordinates around the assumed centre."""
    return wong_on_grid(source, 2*gate_offset/V_PER_NU - nu, 2*bias_offset - bias)["didv"]


def score(target, candidates):
    if not (np.isfinite(target).all() and np.isfinite(candidates).all()):
        raise ValueError("Missing mirror samples")
    index, loss, _ = oracle_fit(candidates, target)
    power = np.sum(centered(target)**2)
    if power <= 0:
        raise ValueError("Need nonconstant measured spectra")
    return index, dict(shape_r2=1-loss/power, rmse_ns=np.sqrt(loss/target.size))


def compare(low, high):
    nu = NU[NU >= 0.3]
    electron = wong_on_grid(low, nu, BIAS)["didv"]
    holes = wong_on_grid(low, -nu, BIAS)["didv"]
    other = wong_on_grid(high, -nu, BIAS)["didv"]
    offsets = [(g, v) for g in np.linspace(-0.5, 0.5, 11) for v in np.linspace(-1.5, 1.5, 13)]
    nominal = offsets.index((0., 0.))
    maps = {name: np.stack([reflected(src, nu, BIAS, g, v) for g, v in offsets])
            for name, src in (("low", low), ("high", high))}
    result = []
    for lo, hi in ((0.3, 3.3), (0.3, 1.), (1.1, 2.), (2.1, 3.3)):
        mask = (nu >= lo) & (nu <= hi)
        y = electron[mask]
        row = dict(abs_nu=[lo, hi], n=int(mask.sum()),
                   electron_shape_fraction=np.sum(centered(y)**2)/np.sum(centered(electron)**2),
                   high_to_low_holes=score(holes[mask], other[None, mask])[1])
        for name, batch in maps.items():
            i, best = score(y, batch[:, mask])
            row[name] = dict(nominal=score(y, batch[None, nominal, mask])[1],
                             best=best, gate_offset_v=offsets[i][0], bias_offset_mv=offsets[i][1])
        result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    root = Path(os.environ.get("CASCADE_HUNTERS_DATA", ""))
    if not root.is_absolute() or not root.is_dir() or args.run.resolve().is_relative_to(root.resolve()):
        parser.error("Provide an absolute data directory and a separate run path")
    sources, info = {}, {}
    for name in ("low", "high"):
        path = root / f"experiment/wong2020/fig1c_{name}_res.npz"
        with np.load(path, allow_pickle=False) as data:
            sources[name] = {key: data[key] for key in ("gate", "bias", "current", "didv")}
        info[name] = file_info(path, root)
    if info != json.loads((args.run / "controls.json").read_text())["inputs"]:
        raise ValueError("Mismatched Wong inputs")
    modules = Path(__file__).resolve().parents[1] / "src/cascade_science"
    files = [Path(__file__), *(modules / f"{k}.py" for k in ("experiment", "fit", "forward", "cause"))]
    result = dict(inputs=info, command=shlex.join([sys.executable, *sys.argv]), platform=platform.platform(),
                  source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                  comparisons=compare(**sources))
    content = json.dumps(result, indent=2, allow_nan=False)
    with (args.run / "mirror.json").open("x") as handle:
        handle.write(content + "\n")
    print(content)


if __name__ == "__main__":
    main()
