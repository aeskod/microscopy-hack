"""Зафиксировать и сгенерировать вторые 500 конкурсов в отдельном каталоге."""
import hashlib
from pathlib import Path

from contest100_cpu import CACHE, OUT, execute, freeze, plan, read, require

PREFIX = "773219bc5859cc1b775de720e1ffe08b4a68c30b9f3951f9db0186080eb22860"


def main():
    # A stale cache could silently mix jobs from two different plans.
    if OUT.exists() or CACHE.exists():
        raise FileExistsError("Start this experiment in a clean working directory")
    OUT.mkdir(parents=True)
    CACHE.mkdir()
    data = plan(1000)
    old = dict(data, contests=data["contests"][:500])
    require(freeze(OUT / "prefix.json", old) == PREFIX, "different development set")
    data.update(contests=data["contests"][500:], rule="Probe runner-up iff >=5/6 C votes, no gap")
    data["rule_sha256"] = hashlib.sha256(Path("src/cascade_matcher/hybrid.py").read_bytes()).hexdigest()
    print("holdout", freeze(OUT / "holdout.json", data), data["rule_sha256"], flush=True)
    jobs = list(enumerate(row for c in data["contests"] for row in c["rows"]))
    execute("gen", jobs, 16)
    rows = read("gen", 500)
    require(len({r[2] for r in rows}) == len(rows), "duplicate FFT")


if __name__ == "__main__":
    main()
