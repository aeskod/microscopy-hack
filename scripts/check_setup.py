"""Verify the local Cascade Hunters dataset and IPT solver imports offline."""

import os
import subprocess
import sys
from pathlib import Path

import cascade_hunters as ch
import numba


ROOT = Path(__file__).resolve().parents[1]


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


def main():
    data_path = Path(os.environ.get("CASCADE_HUNTERS_DATA") or ROOT / "data" / "cascade-hunters")
    data_path = data_path.expanduser().resolve()
    require(data_path.is_dir(), f"Cascade Hunters dataset directory is missing: {data_path}")
    os.environ["CASCADE_HUNTERS_DATA"] = str(data_path)

    theory = ch.theory_index()
    require(len(theory) == 86, f"Expected 86 theory cascades, found {len(theory)}")
    require(len({row["name"] for row in theory}) == len(theory), "Duplicate theory cascade names")
    for row in theory:
        cascade = ch.load_theory(row["name"], mirror=False)
        label = f"theory/{row['name']}"
        require(cascade.nu.size == row["n_points"], f"{label}: filling count differs from the index")
        check_map(vars(cascade), ("nu", "w"), ("Af", "Ac"), label)

    dev = ch.pseudo_ids("dev")
    answers = ch.dev_answers()
    require(len(dev) == 60, f"Expected 60 dev pseudo-experiments, found {len(dev)}")
    require(set(answers) == set(dev), "Dev answer IDs differ from the dev pseudo-experiment IDs")

    test = ch.pseudo_ids("test")
    require(len(test) == 240, f"Expected 240 test pseudo-experiments, found {len(test)}")
    for split, ids in (("dev", dev), ("test", test)):
        for pid in ids:
            pseudo = ch.load_pseudo(pid, split)
            check_map(pseudo, ("bias", "gate"), ("didv", "current"), f"pseudo/{split}/{pid}")

    experiments = ch.list_experiments()
    require(len(experiments) == 5, f"Expected 5 real datasets, found {len(experiments)}")
    panel_count = sum(len(panels) for panels in experiments.values())
    require(panel_count == 11, f"Expected 11 real panels, found {panel_count}")
    for dataset, panels in experiments.items():
        require(panels, f"experiment/{dataset}: no panels found")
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

    print(f"Dataset: {data_path}")
    print(
        f"Read {len(theory)} theory cascades, {len(dev)} dev pseudo-experiments with "
        f"{len(answers)} matching answers, {len(test)} test pseudo-experiments, "
        f"and {panel_count} panels across {len(experiments)} real datasets."
    )
    print(f"Numba {numba.__version__} imported and the IPT solver help command succeeded.")


if __name__ == "__main__":
    main()
