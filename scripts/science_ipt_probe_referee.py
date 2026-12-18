"""Re-score public dev rankings and replay two cases through the unchanged probe search."""

import argparse
from dataclasses import replace
from hashlib import file_digest
import json
from pathlib import Path
from types import SimpleNamespace

import cascade_hunters as ch
from cascade_hunters._pseudoexp import Grid, make_pseudo, nuisance_off
from cascade_hunters.baseline import prep
from cascade_hunters.io import data_dir, mirrored
from cascade_hunters.score import score
from cascade_matcher.matcher import Candidate
from cascade_matcher.physical import PhysicalSearch
import numpy as np
from scipy.signal import fftconvolve


CASES = ("pe_4698", "pe_3317")
MODES = ("archive_raw", "archive_matched", "hybrid", "eighth")
ARCHIVE = Path("outputs/probe_impact_primary.piwI7yez_results")
REBUILT = Path("outputs/probe_impact_primary.K7x8N4yH_results")


def sha(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def matched(w, spectra, target):
    fine = np.arange(-19200, 19201) / 64
    kernel = np.exp(-.5 * (np.arange(-192, 193) / 32)**2)
    lines = spectra.reshape(-1, len(w))
    grid = np.stack([np.interp(fine, w, line) for line in lines])
    blurred = fftconvolve(grid, (kernel / kernel.sum())[None, :], axes=-1, mode="same")
    indices = np.searchsorted(fine, target)
    assert np.array_equal(target, fine[indices])
    return blurred[:, indices].reshape(*spectra.shape[:-1], len(target))


def load_replacement(mode, name, archive, archive_sha):
    nonnegative = archive.nu >= 0
    nu = archive.nu[nonnegative]
    if mode == "archive_matched":
        w = archive.w
        spectra = np.stack((archive.Af[nonnegative], archive.Ac[nonnegative]))
    else:
        folder = Path("outputs") / f"sampling_{mode}" / name
        assert read(folder / "source.json") == {name + ".npz": archive_sha}
        path = folder / "states.npz"
        assert sha(path) == read(folder / "status.json")["saved"]
        with np.load(path, allow_pickle=False) as state:
            indices = np.searchsorted(state["nu"], nu)
            assert np.array_equal(state["nu"][indices], nu)
            w = state["w"]
            spectra = np.stack((state["af"][indices], state["ac"][indices]))
        step = {"hybrid": .25, "eighth": .03125}[mode]
        assert np.array_equal(w, np.arange(-300, 300 + step, step))
    f, c = matched(w, spectra, archive.w)
    return mirrored(replace(archive, nu=nu, Af=f, Ac=c, meta={"name": name}))


def official_recount(labels, answers):
    root = data_dir()
    old, new = (read(folder / "run.json") for folder in (ARCHIVE, REBUILT))
    inputs = old["inputs"]
    assert old["data"] == new["data"] and old["revision"] == new["revision"] and inputs == new["inputs"]
    assert set(labels) == set(inputs["archive"])
    assert set(answers) == set(inputs["dev"]) == set(ch.pseudo_ids("dev"))
    assert inputs["theory_index"] == sha(root / "theory/ipt/index.csv")
    assert inputs["dev_answers"] == sha(root / "pseudo/dev/answers.csv")
    for name, expected in inputs["archive"].items():
        assert sha(root / "theory/ipt" / f"{name}.npz") == expected
    for pid, files in inputs["dev"].items():
        for key, expected in files.items():
            assert sha(root / "pseudo/dev" / pid / f"{key}.npy") == expected
    reports, saved, hashes = {}, {}, {}
    for folder in (ARCHIVE, REBUILT):
        for file in sorted(folder.glob("*.json")):
            if file.stem in {"run", "imported", "comparisons", "outputs"}:
                continue
            rankings = read(file)["probe_scores"]
            assert set(rankings) == set(answers)
            for ranking in rankings.values():
                assert {name for name, _ in ranking} == set(labels) and len(ranking) == len(labels)
            submission = {pid: labels[max(ranking, key=lambda row: row[1])[0]]
                          for pid, ranking in rankings.items()}
            reports[file.stem] = score(submission, answers)
            saved[file.stem] = {pid: rankings[pid] for pid in CASES}
            hashes[file.stem] = sha(file)
    return old["data"], old["revision"], inputs["archive"], reports, saved, hashes


def replay(mode, names, labels, archive_sha, samples):
    def candidate(name, similarity, calibration):
        t, e, w = (labels[name][key] for key in ("theta", "eps", "w0w1"))
        return Candidate(name, t, e, w, float(similarity), calibration)

    fits = {pid: [] for pid in samples}
    for start in range(0, len(names), 8):
        chunk = names[start:start + 8]
        baseline = SimpleNamespace(bias=Grid.like("wong2020-low").bias)
        search = PhysicalSearch(SimpleNamespace(baseline=baseline, names=chunk, _candidate=candidate))
        if mode != "archive_raw":
            search.cascades = [load_replacement(mode, name, c, archive_sha[name])
                               for name, c in zip(chunk, search.cascades, strict=True)]
            assert np.array_equal(search.supports, [c.nu[-1] for c in search.cascades])
        for pid, sample in samples.items():
            fits[pid].extend((c.name, c.score) for c in search.rank(sample, "probe"))
    return {pid: sorted(rows, key=lambda row: row[1], reverse=True) for pid, rows in fits.items()}


def source_swap(name, sample, archive_sha):
    """Hold the physical label, gate grid and warm-broad nuisance fixed; swap source only."""
    archive = ch.load_theory(name)
    templates = {mode: load_replacement(mode, name, archive, archive_sha[name])
                 for mode in ("archive_matched", "eighth")}
    grid = Grid(sample["bias"], sample["gate"])
    nuisance = dict(nuisance_off(), T_exp=1.25, V_mod=.625, sigma_E=.5, sigma_nu=.0125, r_cf=.075)
    renders = {mode: prep(make_pseudo(c, nuisance, grid, max_nu_gap=.152, clip_gate=False,
                                    noise=False)["didv"], grid.bias) for mode, c in templates.items()}
    return {truth: {trial: float(np.sqrt(np.mean((y - x)**2))) for trial, x in renders.items()}
            for truth, y in renders.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    labels = {row["name"]: row for row in ch.theory_index()}
    answers = ch.dev_answers()
    data, revision, archive_sha, recount, stored, input_hashes = official_recount(labels, answers)
    samples = {pid: ch.load_pseudo(pid, "dev") for pid in CASES}
    reranked = {}
    for mode in MODES:
        reranked[mode] = replay(mode, list(labels), labels, archive_sha, samples)
        for pid, rerank in reranked[mode].items():
            previous = dict(stored[mode][pid])
            np.testing.assert_allclose([value for _, value in rerank], [previous[name] for name, _ in rerank],
                                       atol=5e-7, rtol=0)
            assert rerank[0][0] == stored[mode][pid][0][0]
        print(mode, {pid: top[:3] for pid, top in reranked[mode].items()}, flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    evidence = dict(data=data, revision=revision, script_sha256=sha(Path(__file__)),
                    input_rankings_sha256=input_hashes, official_recount=recount,
                    dev_truth={pid: answers[pid] for pid in CASES}, reranked=reranked,
                    source_swap=source_swap(answers["pe_3317"]["cascade"], samples["pe_3317"], archive_sha))
    (args.output / "audit.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
