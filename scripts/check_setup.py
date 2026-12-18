"""Verify the local Cascade Hunters dataset and IPT solver imports offline."""

import os
import subprocess
import sys
from pathlib import Path

import cascade_hunters as ch
import numba

if __package__:
    from .download_data import DATA, REVISION, verify_snapshot
else:
    from download_data import DATA, REVISION, verify_snapshot


ROOT = Path(__file__).resolve().parents[1]
PANEL_COUNTS = {
    "choi2021natphys": 1,
    "hu2025": 1,
    "oh2021": 2,
    "wong2020": 4,
    "xiao2026": 6,
    "yu2022": 3,
    "zhang2026": 3,
}


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def check_map(data, axes, maps, label):
    first, second = (data[axis] for axis in axes)
    require(
        first.ndim == second.ndim == 1 and first.size > 0 and second.size > 0,
        f"{label}: expected nonempty 1D axes {axes}, got {first.shape} and {second.shape}",
    )
    shape = (first.size, second.size)
    for name in maps:
        actual = data[name].shape
        require(actual == shape, f"{label}: {name} has shape {actual}, expected {shape}")


def check_panel_counts(experiments):
    counts = {dataset: len(panels) for dataset, panels in experiments.items()}
    require(counts == PANEL_COUNTS, f"Expected panels per dataset {PANEL_COUNTS}, found {counts}")


def main():
    data_path = Path(os.environ.get("CASCADE_HUNTERS_DATA") or DATA)
    data_path = data_path.expanduser().resolve()
    require(data_path.is_dir(), f"Cascade Hunters dataset directory is missing: {data_path}")
    os.environ["CASCADE_HUNTERS_DATA"] = str(data_path)
    ch.data_dir.cache_clear()

    try:
        dev = ch.pseudo_ids("dev")
        test = ch.pseudo_ids("test")
    except OSError as exc:
        raise SystemExit(f"Cannot read pseudo-experiment directories: {exc}") from exc
    require(len(dev) == 60, f"Expected 60 dev pseudo-experiments, found {len(dev)}")
    require(len(test) == 240, f"Expected 240 test pseudo-experiments, found {len(test)}")
    try:
        verify_snapshot(data_path)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    theory = ch.theory_index()
    require(len(theory) == 86, f"Expected 86 theory cascades, found {len(theory)}")
    require(len({row["name"] for row in theory}) == len(theory), "Duplicate theory cascade names")
    for row in theory:
        cascade = ch.load_theory(row["name"], mirror=False)
        label = f"theory/{row['name']}"
        require(cascade.nu.size == row["n_points"], f"{label}: filling count differs from the index")
        check_map(vars(cascade), ("nu", "w"), ("Af", "Ac"), label)

    answers = ch.dev_answers()
    require(set(answers) == set(dev), "Dev answer IDs differ from the dev pseudo-experiment IDs")

    for split, ids in (("dev", dev), ("test", test)):
        for pid in ids:
            pseudo = ch.load_pseudo(pid, split)
            require(pseudo["meta"]["id"] == pid, f"pseudo/{split}/{pid}: metadata ID mismatch")
            check_map(pseudo, ("bias", "gate"), ("didv", "current"), f"pseudo/{split}/{pid}")

    experiments = ch.list_experiments()
    check_panel_counts(experiments)
    panel_count = sum(len(panels) for panels in experiments.values())
    for dataset, panels in experiments.items():
        for panel in panels:
            experiment = ch.load_experiment(dataset, panel)
            label = f"experiment/{dataset}/{panel}"
            array_specs = experiment["panel_meta"]["arrays"]
            require(
                experiment.keys() - {"meta", "panel_meta"} == array_specs.keys(),
                f"{label}: arrays differ from the panel metadata",
            )
            for name, spec in array_specs.items():
                actual = experiment[name].shape
                shape = tuple(spec["shape"])
                require(actual == shape, f"{label}: {name} has shape {actual}, expected {shape}")

    solver = ROOT / "external" / "tbg-ipt" / "src" / "dmft_ipt.py"
    subprocess.run([sys.executable, "-B", str(solver), "--help"], check=True, stdout=subprocess.DEVNULL)

    print(f"Dataset: {data_path} ({REVISION})")
    print(
        f"Read {len(theory)} theory cascades, {len(dev)} dev pseudo-experiments with "
        f"{len(answers)} matching answers, {len(test)} test pseudo-experiments, "
        f"and {panel_count} panels across {len(experiments)} real datasets."
    )
    print(f"Numba {numba.__version__} imported and the IPT solver help command succeeded.")


if __name__ == "__main__":
    main()
