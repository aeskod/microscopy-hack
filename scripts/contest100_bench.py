"""Повтор случайных карт без изменения основного кеша."""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import contest100_cpu as cpu
from cnn_scale_data import require


def main():
    plan = json.loads((cpu.OUT/"plan500.json").read_text())
    rows = [r for c in plan["contests"] for r in c["rows"]]
    inputs, predictions = cpu.read("gen", 500), cpu.read("probe", 500)
    ids = np.random.default_rng(91104728).choice(len(rows), 96, replace=False).tolist()
    report = {}
    with TemporaryDirectory(dir=".") as tmp:
        cpu.CACHE = Path(tmp).resolve()
        for name, fn, tasks, expected, init in (
            ("gen", cpu.generate, [(i, rows[i]) for i in ids], inputs, None),
            ("probe", cpu.probe, [inputs[i] for i in ids], predictions, cpu.init),
        ):
            stats = {}
            for n in (1, 16):
                with ProcessPoolExecutor(n, initializer=init) as pool:
                    cpu.timed(pool, fn, tasks[:2*n])
                    result, elapsed, pids = cpu.timed(pool, fn, tasks)
                    require(pids == n, "workers")
                    require([list(r) for r in result] == [expected[i] for i in ids], "replay")
                    stats[str(n)] = elapsed
            stats["speedup"] = stats["1"]/stats["16"]
            report[name] = stats
            print(name, stats, flush=True)
    (cpu.OUT/"timing.json").write_text(json.dumps(dict(ids=ids, results=report), indent=2))


if __name__ == "__main__":
    main()
