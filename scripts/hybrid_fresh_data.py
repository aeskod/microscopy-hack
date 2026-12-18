"""Generate contests 1001–2000 or 2001–3000 and pack observations for GPU scoring in blocks."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from cascade_hunters._pseudoexp import Grid
from cascade_hunters.baseline import prep
from cnn_bench import spectrum
from contest100_cpu import CACHE, NAMES, OUT, freeze, plan, require, sha
from hybrid_ties import SEED, generate

BLOCK = 24000
COUNT = 240000


def synthesize(row):
    sample = generate(row)
    image = np.ascontiguousarray(spectrum(sample))
    gate = sample["gate"]
    require(np.array_equal(gate, np.arange(gate[0], gate[-1]+1)), "gate")
    obs = prep(sample["didv"], Grid.like().bias).T
    obs -= obs.mean(axis=1, keepdims=True)
    return (int(gate[0]), int(gate[-1])), image, obs.astype(np.float32)


def stress_digest(row):
    return hashlib.sha256(np.ascontiguousarray(spectrum(generate(row)))).digest()


def known_inputs(pool, top3):
    old = Path(os.environ["OLD"])
    known = set(map(bytes, np.load(old/"cache/previous.npy", allow_pickle=False)))
    require(len(known) == 518292, "training and control")
    for base in (old, Path(os.environ["SECOND"])):
        for i in range(500):
            block = base / f"outputs/contest100/gen{i:03}.json"
            known.update(bytes.fromhex(row[2]) for row in json.loads(block.read_text()))
    require(len(known) == 758292, "previous contests")
    names = ["th1.06_w0.7_xi10_eps6", "th1.08_w0.7_xi10_eps6"]
    stress = [("hard", "miscalibrated", NAMES.index(name), [SEED, i, j])
              for i in range(2000) for j, name in enumerate(names)]
    known.update(pool.map(stress_digest, stress, chunksize=16))
    require(len(known) == 762292, "stress set")
    if top3:
        previous = Path(os.environ["THIRD"]) / "outputs/contest100"
        for j in range(COUNT // BLOCK):
            known.update(map(bytes, np.load(previous/f"hash{j}.npy", allow_pickle=False)))
        require(len(known) == 1002292, "contests 1001–2000")
    return known


def main(top3=False):
    OUT.mkdir(parents=True)
    CACHE.mkdir()
    data = plan(3000 if top3 else 2000)
    for i, root in enumerate(("OLD", "SECOND")):
        path = Path(os.environ[root])/"outputs/contest100"/("plan500.json" if i == 0 else "holdout.json")
        require(data["contests"][500*i:500*(i+1)] == json.loads(path.read_text())["contests"], root)
    if top3:
        previous = Path(os.environ["THIRD"]) / "outputs/contest100/holdout.json"
        require(data["contests"][1000:2000] == json.loads(previous.read_text())["contests"], "THIRD")
        data.update(contests=data["contests"][2000:], start=2000,
                    rule="Any dissent: refine_gate on first three, max score in Probe order; else Probe")
    else:
        data.update(contests=data["contests"][1000:], rule=">=5 runner votes; 3-3 refine_tie; else Probe")
    data["rule_sha256"] = sha(Path("src/cascade_matcher/hybrid.py"))
    data["sources"] = {str(p): sha(p) for folder in ("src/cascade_matcher", "scripts")
                       for p in Path(folder).glob("*.py")}
    print("plan", freeze(OUT/"holdout.json", data), flush=True)
    rows = [r[1:] for c in data["contests"] for r in c["rows"]]
    fresh = set()
    with ProcessPoolExecutor(15) as pool:
        known = known_inputs(pool, top3)
        for j, start in enumerate(range(0, COUNT, BLOCK)):
            groups = {}
            images = np.empty((BLOCK,188,57), dtype=np.float32)
            hashes = []
            jobs = pool.map(synthesize, rows[start:start+BLOCK], chunksize=16)
            for i, (key, image, obs) in enumerate(jobs):
                digest = hashlib.sha256(image).digest()
                require(digest not in known and digest not in fresh, "duplicate input")
                fresh.add(digest)
                hashes.append(digest)
                images[i] = image
                groups.setdefault(key, []).append((i, obs))
            np.save(OUT/f"hash{j}.npy", np.asarray(hashes, dtype="V32"))
            np.save(CACHE/f"fft{j}.npy", images)
            keys = sorted(groups, key=lambda k: -len(groups[k]))
            for k, key in enumerate(keys):
                ids, obs = zip(*groups.pop(key))
                np.savez(CACHE/f"obs{j}_{k}.npz", ids=ids, obs=np.stack(obs))
            freeze(OUT/f"groups{j}.json", keys)
            print("generated", len(fresh), flush=True)
    require(len(fresh) == COUNT, "incomplete generation")
    freeze(OUT/"audit.json", dict(fresh=len(fresh), known=len(known), overlap=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top3", action="store_true")
    main(parser.parse_args().top3)
