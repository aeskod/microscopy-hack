"""Независимое восстановление блоков, для которых нет записи в журнале Sage."""
import json
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import contest100_cpu as cpu
from cnn_scale_data import require, sha


def main():
    base = cpu.OUT
    target = base/"sage"
    target.mkdir(exist_ok=True)
    logged = []
    for log in ("cpu.log","extend.log"):
        for line in (base/log).read_text().splitlines():
            fields = line.split()
            if fields[0]=="probe" and fields[1].isdigit():
                require(fields[3]=="16", line)
                logged.append(int(fields[1])-1)
    require(len(logged)==len(set(logged)), "logs")
    jobs = cpu.read("gen",500)
    missing = sorted(set(range(500))-set(logged))
    cpu.freeze(target/"blocks.json",dict(local_sage=logged, repeat=missing))
    print(len(logged),len(missing),flush=True)
    t = perf_counter()
    for c in logged:
        name = f"probe{c:03}.json"
        cpu.freeze(target/name,json.loads((base/name).read_text()))
    with ProcessPoolExecutor(16,initializer=cpu.init) as pool:
        for c in missing:
            name = f"probe{c:03}.json"
            if (target/name).exists():
                continue
            result,elapsed,workers = cpu.timed(pool,cpu.probe,jobs[c*240:(c+1)*240])
            cpu.freeze(target/name,result)
            print("sage",c+1,elapsed,workers,flush=True)
    print("total",perf_counter()-t,flush=True)
    cpu.OUT = target
    clean = cpu.read("probe",500)
    cpu.OUT = base
    other = cpu.read("probe",500,original=True)
    print("different numeric rows",sum(a!=b for a,b in zip(clean,other)),
          "different top2",sum(a[:3]!=b[:3] for a,b in zip(clean,other)),flush=True)
    print("DONE")


if __name__=="__main__":
    main()
