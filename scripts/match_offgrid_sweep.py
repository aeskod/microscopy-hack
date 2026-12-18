"""Evaluate the fixed off-grid estimators on a full independent CPU sweep."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from cascade_hunters.forward import Grid, LEVELS, PROFILES, TheoryCascade, make_pseudo, params_for
from cascade_hunters.io import mirrored, theory_index
from cascade_matcher import Matcher
from cascade_matcher.benchmark import PARAMETERS
from cascade_matcher.offgrid import predict

if __package__:
    from .download_data import verify_snapshot
    from .match_offgrid import ROOT, provenance
else:
    from download_data import verify_snapshot
    from match_offgrid import ROOT, provenance


def load_sweep(folder):
    files = sorted(folder.glob("nu_*.npz"))
    if len(files) != 41:
        raise ValueError("Expected all 41 fillings from 0 to 4")
    params = None
    for i, path in enumerate(files):
        with np.load(path, allow_pickle=False) as point:
            if (not bool(point["converged"]) or float(path.stem[3:]) != i / 10
                    or not np.isclose(float(point["nu"]), i / 10, atol=1e-4, rtol=0)):
                raise ValueError(f"Missing or unconverged filling: {path}")
            current = json.loads(str(point["params_json"]))
            if (params is not None and current != params) or (
                    point["terms"].tolist() != ["lmf"] or float(point["T"]) != 11.6
                    or int(point["sample_len"]) != 6 or not np.isfinite(point["Gloc"]).all()
                    or not np.array_equal(point["w"], np.linspace(-300, 300, 2401))):
                raise ValueError(f"Inconsistent sweep: {path}")
            params = current
    truth = {k: params["point"][k] for k in PARAMETERS}
    if any(all(abs(row[k] - truth[k]) < 1e-6 for k in PARAMETERS) for row in theory_index()):
        raise ValueError("Expected an off-grid point")
    return mirrored(TheoryCascade.load(folder)), truth


def evaluate(cascade, seed, repeats):
    matcher = Matcher()
    rows = []
    for i, (level, scale) in enumerate(LEVELS.items()):
        for j in range(repeats):
            rng = np.random.default_rng([seed, i, j])
            params = params_for(PROFILES["mixed"], scale, rng, jitter=(.7, 1.3))
            raw = make_pseudo(cascade, params, Grid.like("wong2020-low"), rng, max_nu_gap=.151)
            sample = {k: raw[k].astype(np.float32) for k in ("gate", "bias", "didv")}
            rows.append(dict(level=level, repeat=j, **predict(matcher, sample)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026121821)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    data = Path(os.environ.get("CASCADE_HUNTERS_DATA", ""))
    output = args.output.resolve()
    if (not data.is_absolute() or output.is_relative_to(data.resolve()) or output.exists()
            or output.is_relative_to(args.sweep.resolve()) or args.repeats < 1):
        parser.error("Set absolute CASCADE_HUNTERS_DATA, positive repeats and a fresh output outside inputs")
    verify_snapshot(data)
    cascade, truth = load_sweep(args.sweep)
    info = provenance()
    info["sha256"][f"scripts/{Path(__file__).name}"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    info["commits"]["external/tbg-ipt"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT / "external/tbg-ipt", text=True).strip()
    rows = evaluate(cascade, args.seed, args.repeats)
    mae = {method: {k: float(np.mean([abs(row[method][k] - truth[k]) for row in rows]))
                    for k in PARAMETERS} for method in ("discrete", "continuous", "joint")}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:
        json.dump(dict(info=info, truth=truth, sweep=cascade.meta, seed=args.seed, repeats=args.repeats,
                       profile="mixed", mae=mae, rows=rows), f, indent=2, allow_nan=False)
    print(json.dumps(mae, indent=2))


if __name__ == "__main__":
    main()
