"""Run isolated timed CPU passes on Linux. Sample the process tree from outside it."""
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import cascade_hunters as ch

from scripts.cpu_distort import THREAD_VARS


def rss(pid):
    proc = Path("/proc") / str(pid)
    try:
        pages = int((proc / "statm").read_text().split()[1])
        children = (proc / "task" / str(pid) / "children").read_text().split()
    except (FileNotFoundError, ProcessLookupError):
        return 0
    return pages * os.sysconf("SC_PAGE_SIZE") + sum(rss(child) for child in children)


def benchmark(root):
    root.mkdir(parents=True)
    meta = dict(argv=sys.argv, python=sys.version, host=platform.node(), numpy=np.__version__,
                scipy=scipy.__version__, affinity=sorted(os.sched_getaffinity(0)),
                threads={k: os.environ[k] for k in THREAD_VARS}, organizer=ch.__file__,
                data=os.environ["CASCADE_HUNTERS_DATA"], pythonpath=os.environ["PYTHONPATH"])
    (root / "environment.json").write_text(json.dumps(meta, indent=2))
    results = {}
    for name, workers in (("serial", 1), ("parallel", 16), ("reverse", 16)):
        out = root / name
        cmd = [sys.executable, "-m", "scripts.cpu_distort", str(out), "--workers", str(workers)]
        if name == "reverse":
            cmd.append("--reverse")
        print(time.asctime(), cmd, flush=True)
        peak = count = 0
        with (root / f"{name}.log").open("x") as log, subprocess.Popen(cmd, stdout=log) as p:
            while p.poll() is None:
                peak = max(peak, rss(p.pid))
                count += 1
                time.sleep(.02)
            if p.returncode:
                raise subprocess.CalledProcessError(p.returncode, cmd)
        summary = json.loads((out / "timing.json").read_text())
        summary.pop("blocks")
        results[name] = dict(summary, peak_sum_rss_MiB=peak / 2**20, rss_samples=count,
                             speedup=results.get("serial", summary)["seconds"] / summary["seconds"])
        print(results[name], flush=True)
        (root / "metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    benchmark(Path(sys.argv[1]))
