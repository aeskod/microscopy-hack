"""Второй расчёт ответов из логитов и сводок из целых чисел."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from contest100_cpu import CACHE, OUT, read
from contest100_predict import GRID, checkpoint
from cnn_scale_data import require, sha


def verify():
    manifest = Path(os.environ["WEIGHTS"])/"SHA256SUMS"
    trained = {}
    for line in manifest.read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        if path.startswith("outputs/C-") and path.endswith("/161280.pt"):
            trained[Path(path).parent.name] = digest
    require(len(trained) == 6, "source hashes")
    archive = np.load(OUT/"predictions.npz", allow_pickle=False)
    info = json.loads((OUT/"inference.json").read_text())
    counts = np.zeros((120000,86), np.int8)
    p = np.zeros_like(counts, dtype=float)
    for head in ("ce","bce"):
        for s in (17,43,91):
            key = f"{head}{s}"
            model = checkpoint(s,head)
            require(trained[model.parent.name] == sha(model) == info["weights"][key]["checkpoint"], key)
            raw = CACHE/f"{key}.npy"
            require(sha(raw)==info["weights"][key]["raw"], key)
            z = np.load(raw, allow_pickle=False).astype(float)
            if head == "ce":
                dist = np.exp(z-z.max(1,keepdims=True))
                p += dist/dist.sum(1,keepdims=True)
                expected = np.argmax(z,axis=1)
            else:
                xy = np.tanh(z/2)*[.05,3,.1]+[1.05,7,.8]
                expected = np.empty(len(z),int)
                for i in range(0,len(z),1000):
                    d = (xy[i:i+1000,None]-GRID)*[50,1,10]
                    expected[i:i+1000] = np.argmin((d*d).sum(-1),axis=1)
            np.testing.assert_array_equal(expected,archive[key])
            counts[np.arange(len(z)),expected] += 1
    p[counts < counts.max(1,keepdims=True)] = -1
    ensemble = p.argmax(1)
    np.testing.assert_array_equal(ensemble,archive["ensemble"])
    rows = np.asarray(read("probe",500))
    runner = rows[:,2].astype(int)
    corrected = (ensemble==runner)&(rows[:,3]-rows[:,4]<.001)
    for seed in [17,43,91]:
        corrected &= archive[f"ce{seed}"]==runner
    np.testing.assert_array_equal(archive["hybrid"],np.where(corrected,runner,rows[:,1]))
    np.testing.assert_array_equal(archive["probe"],rows[:,1])
    data = json.loads((OUT/"plan500.json").read_text())
    y = np.asarray([r[3] for c in data["contests"] for r in c["rows"]])
    level = np.asarray([["easy","medium","hard"].index(r[1])+1 for c in data["contests"] for r in c["rows"]])
    for n in [100,500]:
        dest = OUT/f"all_{n}"
        with (dest/"summary.csv").open() as f:
            summary = list(csv.DictReader(f))
        require(len(summary)==9,"methods")
        for row in summary:
            key = row["method"]
            delta = abs(np.rint((GRID[y]-GRID[archive[key]])*[50,1,10])).astype(int)
            for metric,tolerance in [("exact",[0,0,0]),("near",[1,1,0])]:
                miss = (delta>tolerance).any(1).reshape(500,240)[:n]
                perfect = int((~miss.any(1)).sum())
                require(int(row[metric+"_perfect"])==perfect and
                        int(row[metric+"_errors"])==miss.sum(),key)
                low = binomtest(perfect,n,alternative="greater").proportion_ci().low
                require(abs(low-float(row[metric+"_lower95"]))<1e-10,key)
            points = 100-(miss*level.reshape(500,240)[:n]).sum(1)/4.8
            np.testing.assert_allclose([points.mean(),points.min()],[float(row["mean"]),float(row["worst"])],
                                       atol=1e-10,rtol=0)
        require((OUT/f"probe_{n}/summary.csv").read_text().splitlines()[1] ==
                (dest/"summary.csv").read_text().splitlines()[1], "intermediate")
    print("OK 6 checkpoints, 9 predictions, 2 slices, official scores and lower limits")
    print("changes", corrected.sum(),"corrected", (corrected&(runner==y)).sum(),
          "spoiled", (corrected&(rows[:,1]==y)).sum())


if __name__ == "__main__":
    verify()
