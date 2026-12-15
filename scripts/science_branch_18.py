"""Replace only ±1.8 in one official map to compare verified local GPU branches."""

import argparse
import csv
from dataclasses import asdict, replace
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cascade_science.experiment import BIAS, NU, targets
from cascade_science.fit import Profile
from cascade_science.forward import Nuisance, load_theory, model_normalized, render

CANDIDATE = "th1.06_xi10_eps6"


def one_point(theory, index, af, ac):
    return replace(theory, points=(theory.points[index],), present=theory.present[index:index + 1],
                   af=af, ac=ac)


def verified_row(checkpoint, official, theta):
    with np.load(checkpoint, allow_pickle=False) as other, np.load(official, allow_pickle=False) as base:
        assert_params = json.loads(other["params_json"].item()) == json.loads(base["params_json"].item())
        if (not bool(other["converged"]) or abs(float(other["nu"]) - 1.8) > .00011
                or abs(float(other["theta"]) - theta) > 1e-9
                or abs(float(other["T"]) - 11.6) > 1e-9
                or not np.array_equal(other["w"], base["w"]) or not assert_params
                or other["terms"].tolist() != ["lmf"]):
            raise ValueError(f"Checkpoint does not match the parameters and grid for {CANDIDATE}")
        local = other["Gloc"]
        if local.shape != (base["w"].size, 12) or not np.isfinite(local).all():
            raise ValueError(f"Invalid local Green function in {checkpoint}")
        row = np.argmin(abs(base["nu"] - 1.8))
        spectra = (-local[:, 8:].imag.sum(axis=1) / np.pi,
                   -local[:, :8].imag.sum(axis=1) / np.pi)
        relative = [float(np.linalg.norm(item - base[key][row]) / np.linalg.norm(base[key][row]))
                    for item, key in zip(spectra, ("A_f", "A_c"))]
        take = abs(base["w"]) <= 80
        return [item[take] for item in spectra], relative


def evaluate(root, checkpoint_paths, output):
    theory = load_theory(root)
    idx = [point.name for point in theory.points].index(CANDIDATE)
    index_by_name = {point.name: i for i, point in enumerate(theory.points)}
    official = root / "theory" / "ipt" / f"{CANDIDATE}.npz"
    sources = []
    for resolution in ("low", "high"):
        with np.load(root / "experiment" / "wong2020" / f"fig1c_{resolution}_res.npz",
                     allow_pickle=False) as data:
            sources.append({name: data[name] for name in ("didv", "current", "bias", "gate")})
    samples = targets(*sources, np.ones((NU.size, BIAS.size), dtype=bool))
    with (output / "nuisance_design.csv").open(newline="") as file:
        settings = [Nuisance(**{k: float(row[k]) for k in asdict(Nuisance())})
                    for row in csv.DictReader(file)]
    with (output / "wong_ranks.csv").open(newline="") as file:
        original_ranks = list(csv.DictReader(file))
    chosen = ("low_both", "low_hole", "low_electron", "high_hole", "norm_low_both")
    original = one_point(theory, idx, theory.af[idx:idx + 1], theory.ac[idx:idx + 1])
    nominal = render(original, NU, BIAS, settings[0])[0]
    entries = []
    for path in checkpoint_paths:
        values, row_relative = verified_row(path, official, theory.points[idx].theta)
        af, ac = original.af.copy(), original.ac.copy()
        for dest, value in zip((af, ac), values):
            dest[0, theory.nu == 1.8, :] = value
            dest[0, theory.nu == -1.8, :] = value[::-1]
        model = one_point(theory, idx, af, ac)
        fits = {key: Profile(*samples[key], 1, len(settings)) for key in chosen}
        for i, setting in enumerate(settings):
            raw = render(model, NU, BIAS, setting)
            for key, fit in fits.items():
                fit.update(i, model_normalized(raw, BIAS) if key.startswith("norm_") else raw)
        alternate = render(model, NU, BIAS, settings[0])[0]
        diagnostics = {}
        for key, fit in fits.items():
            before = next(r for r in original_ranks if r["fit"] == key and r["name"] == CANDIDATE)
            nrmse = float(np.sqrt(fit.best()[0][0]))
            others = [r for r in original_ranks if r["fit"] == key and r["name"] != CANDIDATE]
            rank = 1 + sum((float(r["nrmse"]), index_by_name[r["name"]]) < (nrmse, idx)
                           for r in others)
            diagnostics[key] = {"official_nrmse": float(before["nrmse"]), "alternate_nrmse": nrmse,
                                "official_rank": int(before["rank"]), "alternate_rank": rank}
        with path.open("rb") as file:
            digest = file_digest(file, "sha256").hexdigest()
        entries.append({"checkpoint": str(path), "sha256": digest,
                        "relative_L2_AF_row": row_relative[0],
                        "relative_L2_AC_row": row_relative[1],
                        "relative_L2_on_nominal_map": float(np.linalg.norm(alternate - nominal)
                                                           / np.linalg.norm(nominal)),
                        "fits": diagnostics})
    report = {"model": CANDIDATE, "profiles": len(settings), "branches": entries}
    with (output / "branch_18.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/science"))
    args = parser.parse_args()
    root = Path(os.environ.get("CASCADE_HUNTERS_DATA", ""))
    if not root.is_absolute() or not root.is_dir():
        parser.error("CASCADE_HUNTERS_DATA must point to the local dataset directory")
    if args.output.resolve().is_relative_to(root.resolve()):
        parser.error("output must be outside CASCADE_HUNTERS_DATA")
    evaluate(root.resolve(), args.checkpoints, args.output.resolve())


if __name__ == "__main__":
    main()
