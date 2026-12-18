"""Cross-check completed artifacts against the original inputs, training plan and public labels."""
import hashlib
import json
from pathlib import Path
import sys

import cascade_hunters as ch
import numpy as np
from scripts.cnn_bench import SEEDS, KEYS, spectrum
from scripts.cuda86_train import read


def verify(out):
    manifest = json.loads((out / "training.json").read_text())
    maps = read(out / "maps.csv")
    samples = read(out / "measurements.csv")
    labels = np.load(out / "labels.npy")
    assert len(maps) == 86 and len(samples) == 5160
    assert len({r["id"] for r in samples}) == len(samples)
    np.testing.assert_array_equal(labels, [[r[k] for k in KEYS] for r in ch.theory_index()])
    count = 0
    for i, row in enumerate(maps):
        name = row["name"]
        meta = json.loads((out / "maps" / (name+".json")).read_text())
        path = ch.data_dir() / "theory/ipt" / (name+".npz")
        assert meta["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert meta["name"] == ch.theory_index()[i]["name"] and meta["mode"] == "fp64"
        ref = ch.load_theory(name, mirror=False)
        take = np.array([p["ok"] for p in meta["points"]])
        assert bool(take.all()) == (i in manifest["full"])
        count += int(take.sum())
        with np.load(out / "maps" / (name+".npz")) as gpu:
            np.testing.assert_array_equal(gpu["targets"], ref.nu[take])
            assert np.all(abs(gpu["nu"]-gpu["targets"]) < 1e-4)
            for source, key in ((ref.Af, "A_f"), (ref.Ac, "A_c")):
                error = np.linalg.norm(gpu[key]-source[take])/np.linalg.norm(source[take])
                np.testing.assert_allclose(error, float(row[key.lower().replace("_", "")]), atol=1e-14)
        block = samples[i*60:(i+1)*60]
        assert all(int(r["group"]) == i and int(r["rep"]) == j//12 for j, r in enumerate(block))
        assert all(bool(r["audit"]) == (i in manifest["paired"]) for r in block)
        with np.load(out / "images" / f"{i}.npz") as images:
            if i in manifest["full"]:
                np.testing.assert_array_equal(images["original"], images["reduced"])
            for k in images.files:
                assert images[k].dtype == np.float32 and np.isfinite(images[k]).all()
    assert count == sum(int(m["valid"]) for m in maps)
    dev = np.load(out / "dev.npy")
    answers = ch.dev_answers()
    for j, row in enumerate(read(out / "dev.csv")):
        uid = row["id"]
        np.testing.assert_array_equal(dev[j], spectrum(ch.load_pseudo(uid)))
        np.testing.assert_array_equal(labels[int(row["group"])], [answers[uid][k] for k in KEYS])
        assert row["level"] == answers[uid]["level"]
    assert len(dev) == len(answers) == 60
    scores = read(out / "scores.csv")
    for seed in SEEDS:
        runs = {r["variant"]: r for r in manifest["runs"] if r["seed"] == seed}
        assert len(runs) == len(manifest["variants"]) and len({r["initial"] for r in runs.values()}) == 1
        assert runs["ref"]["steps"] == runs["matched86"]["steps"]
        for a, b in (("ref", "cuda"), ("joint_ref", "joint_cuda")):
            if a in runs:
                assert runs[a]["order"] == runs[b]["order"] and runs[a]["steps"] == runs[b]["steps"]
        for name in runs:
            pred = np.load(out / "nets" / f"{name}-{seed}.npy")
            assert pred.shape == (len(manifest["tests"]), 3) and np.isfinite(pred).all()
        control, = [r for r in scores if r["model"] == "all86" and r["split"] == "dev" and int(r["seed"]) == seed]
        print("dev control", seed, control["exact"], control["near"], control["score"])
    print("Verified", count, "nodes,", len(manifest["runs"]), "training runs")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
