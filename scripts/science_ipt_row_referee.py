"""Stress two public dev comparisons with shared calibration and gate weights."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import gzip
from itertools import product
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
from numba import njit

from cascade_hunters import io
from cascade_hunters._pseudoexp import Grid
from cascade_hunters.score import score as official_score
from cascade_matcher import physical as ph
from cascade_matcher.matcher import Calibration
from science_ipt_probe_impact import digest, read_atlas
from science_ipt_probe_rows import make_pair


CASES = {"ef23a5e": "pe_3317", "1f0c22f": "pe_7203"}
WEIGHTS = ("outside", "half", "all", "double", "inside")
WARMTH = (0., 1., 2.)
ENERGY = np.array(list(product(ph.ENERGY_OFFSETS, ph.TIP_SLOPES)))
ATOL = 5e-7


@njit
def path_scores(dot, power, cross, lower, upper, fraction, shifts, weight, observed_norm):
    scores = np.empty((len(weight), shifts.shape[0], shifts.shape[1]))
    for e in range(shifts.shape[0]):
        for h in range(shifts.shape[1]):
            sums = np.zeros((len(weight), 2))
            for g in range(shifts.shape[2]):
                left, right = lower[h, g], upper[h, g]
                shift, f = shifts[e, h, g], fraction[h, g]
                ds, ps = np.float64(dot[g, left, shift]), np.float64(power[left, shift])
                if f > 0:
                    ds = (1-f)*ds + f*dot[g, right, shift]
                    ps = ((1-f)**2*ps + f*f*power[right, shift]
                          + 2*f*(1-f)*cross[left, shift])
                for w in range(len(weight)):
                    sums[w, 0] += weight[w, g]*ds
                    sums[w, 1] += weight[w, g]*ps
            for w in range(len(weight)):
                scores[w, e, h] = sums[w, 0] / (observed_norm[w]*np.sqrt(sums[w, 1]) + 1e-12)
    return scores


def indices(axis, filling, linear):
    if not linear:
        nearest = ph._nearest(axis, filling)
        return nearest, nearest, np.zeros_like(filling)
    upper = np.searchsorted(axis, filling).clip(1, len(axis)-1)
    lower = upper - 1
    fraction = ((filling-axis[lower])/(axis[upper]-axis[lower])).clip(0, 1)
    return lower, upper, fraction


def fit_scores(cascade, bias, sample, reference):
    search = ph.PhysicalSearch.__new__(ph.PhysicalSearch)
    search.cascades, search.bias = [cascade], bias
    observed = search.observation(sample, False)
    observed32 = observed.astype(np.float32)
    gate = sample["gate"]
    common_gate = [reference.gate_offset, reference.gate_scale, reference.gate_quadratic]
    reference_nu = ph.filling_at_gate(gate, *common_gate)
    window = (2.75 <= abs(reference_nu)) & (abs(reference_nu) <= 3.05)
    if not window.any() or window.all():
        raise ValueError("Degenerate reference gate window")
    weights = np.where(window, np.array([0., .5, 1., 2., 1.])[:, None],
                      np.array([1., 1., 1., 1., 0.])[:, None])
    norms = np.sqrt(weights @ np.square(observed).sum(axis=1))
    parameters, filling = ph._gate_hypotheses(gate, cascade.nu[-1], True)
    parameters = np.vstack([parameters, common_gate])
    filling = np.vstack([filling, reference_nu])
    common_energy = np.flatnonzero(np.all(ENERGY == [reference.bias_offset, reference.tip_slope], axis=1)).item()
    shift = np.rint((ENERGY[:, 0, None, None] + ENERGY[:, 1, None, None]*filling) / ph.SHIFT_STEP)
    shift = (shift.astype(np.int16) + ph.SHIFT_MAX).clip(0, 2*ph.SHIFT_MAX)
    results = {}
    max_direct_error = 0.
    for warmth in WARMTH:
        flat, power = search._make_bank(warmth, False, ph.SHIFT_MAX)
        templates = flat.T.reshape(*power.shape[1:], -1)
        dot = (observed32 @ flat).reshape(len(gate), *power.shape[1:])
        cross = (templates[:-1]*templates[1:]).sum(axis=-1)
        for linear in (False, True):
            method = "linear" if linear else "nearest"
            lower, upper, fraction = indices(cascade.nu, filling, linear)
            scores = path_scores(dot, power[0], cross, lower, upper, fraction, shift, weights, norms)
            for w, label in enumerate(WEIGHTS):
                free = scores[w, :, :-1]
                e, h = np.unravel_index(free.argmax(), free.shape)
                fits = [("free", e, h)]
                if warmth == reference.energy_resolution:
                    fits.append(("common", common_energy, len(parameters)-1))
                for calibration, e, h in fits:
                    key = method, calibration, label
                    value = float(scores[w, e, h])
                    if key in results and value <= results[key]["score"]:
                        continue
                    f = fraction[h]
                    row = templates[lower[h], shift[e, h]]*(1-f[:, None])
                    row += templates[upper[h], shift[e, h]]*f[:, None]
                    direct = np.sum(weights[w, :, None]*row*observed)
                    direct /= norms[w]*np.sqrt(np.sum(weights[w, :, None]*row**2)) + 1e-12
                    max_direct_error = max(max_direct_error, abs(direct-value))
                    lo = np.isclose(np.abs(cascade.nu[lower[h]]), 2.9, atol=1e-6, rtol=0)
                    hi = np.isclose(np.abs(cascade.nu[upper[h]]), 2.9, atol=1e-6, rtol=0)
                    mass = (1-f)*lo + f*hi
                    results[key] = dict(score=value, gate_fit=parameters[h].tolist(),
                                        energy_fit=ENERGY[e].tolist(), warmth=warmth,
                                        node29_gate=gate[mass > 0].tolist(),
                                        node29_weights=mass[mass > 0].tolist())
    if max_direct_error > ATOL:
        raise ArithmeticError(f"Direct template scoring differs: {max_direct_error}")
    return results, max_direct_error, gate[window].tolist()


def with_archived_node(archive, eighth, node):
    select = np.isclose(np.abs(eighth.nu), node, atol=1e-6, rtol=0)
    if not np.array_equal(archive.nu, eighth.nu) or select.sum() not in (0, 2):
        raise ValueError(f"Incompatible mirrored node {node}")
    return replace(eighth, Af=np.where(select[:, None], archive.Af, eighth.Af),
                   Ac=np.where(select[:, None], archive.Ac, eighth.Ac))


def scan_summary(path, answers):
    modes = {("archive_matched", None): "archive", ("eighth", None): "eighth",
             ("eighth", 2.9): "restore29", ("eighth", 2.0): "restore20",
             ("archive_matched", 2.9): "put29"}
    predictions = defaultdict(dict)
    with gzip.open(path, "rt") as f:
        for line in f:
            row = json.loads(line)
            mode = modes.get((row["base"], row["nu"]))
            if mode is None:
                continue
            pid = row["id"]
            if pid in predictions[mode] or any(row["truth"][k] != answers[pid][k]
                                              for k in ("theta", "eps", "w0w1", "cascade")):
                raise ValueError(f"Changed case: {pid} ({mode})")
            predictions[mode][pid] = row["prediction"]
    if set(predictions) != set(modes.values()) or any(p.keys() != answers.keys() for p in predictions.values()):
        raise ValueError("Incomplete global scan inputs")
    by_source = defaultdict(dict)
    for pid, answer in answers.items():
        by_source[answer["cascade"]][pid] = answer
    summary = {}
    for mode, p in predictions.items():
        mark = official_score(p, answers)
        exact = sum(round(v["n"]*v["exact"]) for k, v in mark.items() if k != "overall")
        near = sum(round(v["n"]*v["near"]) for k, v in mark.items() if k != "overall")
        # Each source has total weight one regardless of its number of observations.
        source_near = np.mean([np.mean([official_score(p, {pid: a})["overall"] for pid, a in g.items()])
                               for g in by_source.values()])
        summary[mode] = dict(official=mark, exact=exact, near=near, equal_source_near=source_near)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    root = Path("outputs")
    atlas_path = root/"resolution_full02"
    snapshots = {"ef23a5e": Path("data/cascade-hunters").resolve(), "1f0c22f": io.data_dir()}
    references = {
        "ef23a5e": (root/"probe_impact_primary.piwI7yez_results/archive_matched.json",
                    root/"probe_impact_primary.K7x8N4yH_results/eighth.json"),
        "1f0c22f": (root/"new_dev02/archive_matched.json", root/"new_dev02/eighth.json"),
    }
    tracked = {Path(__file__), Path(ph.__file__), Path(io.__file__), Path("uv.lock"),
               Path("scripts/science_ipt_probe_impact.py"), Path("scripts/science_ipt_probe_rows.py"),
               Path("external/cascade-hunters/src/cascade_hunters/score.py"),
               Path("external/cascade-hunters/src/cascade_hunters/baseline.py"),
               Path("external/cascade-hunters/src/cascade_hunters/_pseudoexp.py"),
               atlas_path/"run.json", atlas_path/"inputs.json", atlas_path/"results.json", atlas_path/"states.csv"}
    theories, sources, observed_hashes, observed_ids = {}, {}, {}, {}
    cases, sums, numerical = {}, {}, {}
    for tag, pid in CASES.items():
        os.environ["CASCADE_HUNTERS_DATA"] = str(snapshots[tag])
        io.data_dir.cache_clear()
        bias = Grid.like("wong2020-low").bias
        archive_files = {r["name"]: snapshots[tag]/"theory/ipt"/(r["name"]+".npz") for r in io.theory_index()}
        theories[tag] = {name: digest(f) for name, f in archive_files.items()}
        atlas = read_atlas(atlas_path, theories[tag])
        answers = io.dev_answers()
        sources[tag] = {r["cascade"] for r in answers.values()}
        dev = snapshots[tag]/"pseudo/dev"
        observed_ids[tag] = set(answers)
        observed_hashes[tag] = {key: {i: digest(dev/i/(key+".npy")) for i in answers}
                                for key in ("didv", "current")}
        global_scan = root/"global_row.P1e6IrXt"/tag/"cases.jsonl.gz"
        sums[tag] = scan_summary(global_scan, answers)
        stock = root/"stock29"/f"restore_{tag}.json"
        refs = {k: json.loads(f.read_text()) for k, f in zip(("archive", "eighth", "restore29"),
                                                          (*references[tag], stock), strict=True)}
        stored = {k: dict(v["probe_scores"][pid]) for k, v in refs.items()}
        archive_winner = max(stored["archive"], key=stored["archive"].get)
        truth = answers[pid]["cascade"]
        rival = max(stored["eighth"], key=stored["eighth"].get)
        if archive_winner != truth or rival == truth:
            raise ValueError(f"Expected conflict missing: {tag} {pid}")
        archive_record = next(r for r in refs["archive"]["probe"]["cases"] if r["id"] == pid)
        reference = Calibration(**archive_record["calibration"])
        sample = io.load_pseudo(pid, "dev")
        if not np.allclose(sample["bias"], bias, rtol=0, atol=1e-5):
            raise ValueError(f"Changed measurement axis: {pid}")
        tracked.update([dev/"answers.csv", snapshots[tag]/"theory/ipt/index.csv", global_scan, stock,
                        *references[tag], *(dev/pid/(k+".npy") for k in ("gate", "bias", "didv", "current")),
                        dev/pid/"meta.json"])
        variants = defaultdict(dict)
        max_endpoint_error = max_direct_error = 0.
        for name in (truth, rival):
            tracked.add(archive_files[name])
            folder = atlas[0][name]["eighth"]
            tracked.update(folder/k for k in ("source.json", "status.json", "params.json", "replay.csv", "states.npz"))
            archive, eighth = make_pair(name, atlas, theories[tag], "eighth", [])
            for mode, cascade in (("archive", archive), ("eighth", eighth),
                                  ("restore29", with_archived_node(archive, eighth, 2.9)),
                                  ("restore20", with_archived_node(archive, eighth, 2.0))):
                fits, direct_error, gates = fit_scores(cascade, bias, sample, reference)
                max_direct_error = max(max_direct_error, direct_error)
                if mode in stored:
                    v = fits["nearest", "free", "all"]["score"]
                    max_endpoint_error = max(max_endpoint_error, abs(v-stored[mode][name]))
                for (method, calibration, weight), fit in fits.items():
                    variants[mode, method, calibration, weight][name] = fit
        if max_endpoint_error > ATOL:
            raise ArithmeticError(f"Inconsistent official probe reference {tag}: {max_endpoint_error}")
        cases[tag] = dict(pid=pid, truth=truth, rival=rival, reference=asdict(reference), gates=gates,
                          values=[dict(mode=k[0], interpolation=k[1], calibration=k[2], weight=k[3],
                                       fits=v, gap=v[truth]["score"]-v[rival]["score"])
                                  for k, v in variants.items()])
        numerical[tag] = dict(max_endpoint_error=max_endpoint_error, max_direct_error=max_direct_error)
    old, new = CASES
    overlap = dict(sources={k: len(v) for k, v in sources.items()},
                   common_sources=sorted(sources[old] & sources[new]),
                   common_ids=sorted(observed_ids[old] & observed_ids[new]),
                   common_theory=sum(v == theories[new].get(k) for k, v in theories[old].items()),
                   common_observations={k: len(set(observed_hashes[old][k].values())
                                               & set(observed_hashes[new][k].values()))
                                        for k in ("didv", "current")})
    result = dict(command=sys.argv, python=platform.python_version(), numpy=np.__version__,
                  revision=os.environ["STUDY_REVISION"], affinity=sorted(os.sched_getaffinity(0)), seed=None,
                  input_sha256={str(f): digest(f) for f in sorted(tracked)}, theory_sha256=theories,
                  observation_sha256=observed_hashes,
                  checks=numerical, comparison=cases, scores=sums, overlap=overlap)
    a.out.mkdir(exist_ok=True)
    with (a.out/"referee.json").open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(a.out/"referee.json", numerical, flush=True)


if __name__ == "__main__":
    main()
