"""Replay the full holdout and boundary examples of B and C from their keys."""
import json
from pathlib import Path
import sys

import numpy as np
import cascade_hunters as ch
from cascade_hunters._pseudo_set import LEVELS, PROFILES, params_for
from cascade_hunters._pseudoexp import Grid, make_pseudo

from scripts.cnn_bench import spectrum
from scripts.cpu_distort_verify import same


def compare(root, bench):
    rows = ch.theory_index()
    counts = {}
    for split, reps in (("holdout", [500]), ("A", []), ("B", [5, 49]), ("C", [50, 499])):
        doc = json.loads((root / f"{split}.json").read_text())
        count = 0
        for block in doc["blocks"]:
            keys = np.load(root / block["keys"], allow_pickle=False)
            i = int(keys[0, 0])
            if split == "A":
                with np.load(bench / "parallel" / f"{i:03}.npz", allow_pickle=False) as original:
                    same(np.load(root / block["fft"], allow_pickle=False),
                         original["fft"][:, 0], block["fft"])
                count += len(keys)
                continue
            if not any(keys[0, 1] <= r <= keys[-1, 1] for r in reps):
                continue
            fft = np.load(root / block["fft"], mmap_mode="r", allow_pickle=False)
            theory = ch.load_theory(rows[i]["name"])
            for n, (_, rep, j, k) in enumerate(keys.tolist()):
                if rep not in reps or (split != "holdout" and 4*j+k != (i+rep) % 12):
                    continue
                rng = np.random.default_rng([80331, i, rep, j, k])
                p = params_for(list(PROFILES.values())[k], list(LEVELS.values())[j], rng,
                               jitter=(.7, 1.3))
                sample = make_pseudo(theory, p, Grid.like(), rng, max_nu_gap=.151)
                same(fft[n], spectrum(sample), f"{i}/{rep}/{j}/{k}")
                count += 1
        expected = {"A": 5160, "B": 172, "C": 172, "holdout": 1032}
        if count != expected[split]:
            raise ValueError(f"{split}: {count}")
        counts[split] = count
    print(json.dumps(counts))


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
